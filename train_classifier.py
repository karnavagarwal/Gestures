import numpy as np
import os
from sklearn.model_selection import GroupShuffleSplit
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix

data_location = os.path.join("data", "processed", "hagrid_landmarks.npz")
data = np.load(data_location)

X = data['X']
y = data['y']
users = data['users']
class_names = data['class_names']

#A single user may have multiple images, which could cause trouble in train_val splitting
#Train and val split will be done by users, so as to prevent any possible data leakage
split1 = GroupShuffleSplit(n_splits=1, test_size = 0.3, random_state=158)
for train_id, temp_id in split1.split(X, y, groups = users):
    X_train, X_temp = X[train_id], X[temp_id]
    y_train, y_temp = y[train_id], y[temp_id]
    users_train, users_temp = users[train_id], users[temp_id]
split2 = GroupShuffleSplit(n_splits = 1, test_size = 0.5, random_state=158)
for val_id, test_id in split2.split(X_temp, y_temp, groups = users_temp):
    X_val, X_test = X_temp[val_id], X_temp[test_id]
    y_val, y_test = y_temp[val_id], y_temp[test_id]
    users_val, users_test = users_temp[val_id], users_temp[test_id]

#res1 = np.intersect1d(users_train, users_temp)
#res2 = np.intersect1d(users_val, users_test)
#if (len(res1) == 0 and len(res2)==0):
#    print('legit')
#else:
#    print('trouble')

#data augmentation
class customDataset(Dataset):
    def __init__(self, X, y, augment = False):
        self.X = X
        self.y = y
        self.augment = augment
    def __len__(self):
        return (len(self.X))
    def __getitem__(self, idx):
        x_ = self.X[idx].copy()
        y_ = self.y[idx]
        if self.augment:
            x_ = augmenter(x_)
        return torch.tensor(x_, dtype=torch.float32), torch.tensor(y_, dtype = torch.long)

def augmenter(x):
    x = x.reshape((20, 3))
    dice = np.random.uniform(0, 1, None)
    if dice < 0.5:
        x[:,0] = -1 * x[:,0] #this has been done to allow both left and right hands to be included equally(almost) in the training data
    #CRITICAL: Now, we will randomly rotate the data on the three axes
    # R = R(alpha) * R(beta) * R(gamma), rotation around the three axes
    # (Rv).T = v.T * R.T
    alpha = np.deg2rad(np.random.uniform(-15, 40, None)) #pitch
    beta = np.deg2rad(np.random.uniform(-20, 20, None)) #yaw
    gamma = np.deg2rad(np.random.uniform(-15, 15, None)) #roll
    R_alpha = np.array([[1, 0, 0],
                        [0, np.cos(alpha), -1 * np.sin(alpha)],
                        [0, np.sin(alpha), np.cos(alpha)]])
    R_beta = np.array([[np.cos(beta), 0, np.sin(beta)],
                        [0, 1, 0],
                        [-1 * np.sin(beta), 0, np.cos(beta)]])
    R_gamma = np.array([[np.cos(gamma), -1 * np.sin(gamma), 0],
                        [np.sin(gamma), np.cos(gamma), 0],
                        [0, 0, 1]])
    R = R_alpha @ R_beta @ R_gamma
    x = x @ R.T
    #to account for the hand sizes of real people, which the limited size of the dataset might not cater to, we will now do anisotropic scaling
    xyz = np.random.uniform(0.92, 1.08, size = 3)
    x = x * xyz
    #now for gaussian jitter
    noise = np.random.normal(loc = 0.0, scale = 0.012, size = x.shape)
    x = x + noise
    x = x.flatten()
    x = np.asarray(x, dtype = np.float32)
    return x

class GestureMLP(nn.Module):
    def __init__(self, input_dim = 60, num_classes = 11, droupout = 0.25):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.dropout = droupout
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(droupout),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(droupout),
            nn.Linear(64, num_classes)
        )
    def forward(self, x):
        return self.net(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GestureMLP(60, 11, 0.25)
model.to(device)
criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
weight_decay = 1e-4
lr = 1e-3
optimizer = torch.optim.AdamW(model.parameters(),lr = lr,weight_decay = weight_decay)
epochs = 80
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
best_val_f1 = 0.0
os.makedirs("models", exist_ok=True)
path = os.path.join("models", "model.pt")
train_set = customDataset(X_train, y_train, True)
val_set = customDataset(X_val, y_val, False)
test_set = customDataset(X_test, y_test, False)
train_loader = DataLoader(train_set, 64, True)
val_loader = DataLoader(val_set, 64, False)
test_loader = DataLoader(test_set, 64, False)
#xx, yy = next(iter(train_loader))
#print(xx.shape, xx.dtype, yy.shape, yy.dtype)
for epoch in range(epochs):
    model.train()
    train_loss_sum = 0.0
    train_samples = 0
    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        optimizer.zero_grad()
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()
        train_loss_sum += loss.item() * batch_x.size(0)
        train_samples += batch_x.size(0)
    avg_train_loss = train_loss_sum / train_samples
    model.eval() #immediately validating
    with torch.no_grad():
        val_loss_sum = 0
        val_samples = 0
        val_preds = []
        val_targets = []
        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            val_loss_sum += loss.item() * batch_x.size(0)
            val_samples += batch_x.size(0)
            predictions = torch.argmax(logits, dim = 1)
            val_preds.extend(predictions.cpu().numpy())
            val_targets.extend(batch_y.cpu().numpy())
        avg_val_loss = val_loss_sum / val_samples
        acc = accuracy_score(val_preds, val_targets)
        f1_sc = f1_score(val_targets, val_preds, average = "macro")
        scheduler.step()
        saved_tag = ""
        if f1_sc > best_val_f1:
            best_val_f1 = f1_sc
            model_data = {
                "model_state_dict": model.state_dict(),
                "class_names": class_names.tolist(),
                "input_dim": model.input_dim,
                "num_classes": model.num_classes,
                "dropout": model.dropout,
                "best_val_f1": float(best_val_f1)
            }
            torch.save(model_data, path)
            saved_tag = " [SAVED]"
    print(f"***epoch {epoch+1:02d}: avg train loss->{avg_train_loss:.4f} | avg_val_loss->{avg_val_loss:.4f} | val acc->{acc:.4f} | val f1->{f1_sc:.4f}{saved_tag}***")

#testing
model_data = torch.load(path, map_location=device, weights_only=True)
model.load_state_dict(model_data["model_state_dict"])
model.eval()
with torch.no_grad():
    preds = []
    actual = []
    confs = []
    for batch_x, batch_y in test_loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        logits = model(batch_x)
        probs = torch.softmax(logits, dim = 1)
        batch_conf, batch_pred = torch.max(probs, dim = 1)
        preds.extend(batch_pred.cpu().numpy())
        actual.extend(batch_y.cpu().numpy())
        confs.extend(batch_conf.cpu().numpy())

preds_arr = np.array(preds)
actual_arr = np.array(actual)
confs_arr = np.array(confs)

test_acc = accuracy_score(actual_arr, preds_arr)
test_f1 = f1_score(actual_arr, preds_arr, average = "macro")
correct_mask = preds_arr == actual_arr

print(f"\n=== Test Results (Best Checkpoint | Val F1: {model_data['best_val_f1']:.4f}) ===")
print(f"Test Accuracy : {test_acc:.4f}")
print(f"Test Macro-F1 : {test_f1:.4f}\n")
print(classification_report(actual_arr, preds_arr, target_names=class_names, digits=4))
print("Confusion Matrix (rows = actual, cols = predicted):")
print(confusion_matrix(actual_arr, preds_arr))
print(f"\nMean confidence (correct)   : {confs_arr[correct_mask].mean():.4f}")
if (~correct_mask).any():
    print(f"Mean confidence (incorrect) : {confs_arr[~correct_mask].mean():.4f}")