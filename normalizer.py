import numpy as np

#wrist normalizer
def wrist_normalizer(wlmark): #world landmarks to be fed here, the normal ones are adjusted as per the aspect ratio, we dont want that
    worldLandmarks = np.zeros((21,3), dtype = np.float32)
    for i in range(21):
        worldLandmarks[i][0] = wlmark[i].x
        worldLandmarks[i][1] = wlmark[i].y
        worldLandmarks[i][2] = wlmark[i].z
    worldLandmarks = worldLandmarks - worldLandmarks[0]
    #the wrist is now locked at [0,0,0]
    #the scaling factor here is the distance between the wrist(0) and the knuckle of the middle finger(9), as its lenght doesnt change much with movements of the hand
    #scaler = worldLandmarks[9] - worldLandmarks[0] = worldLandmarks[9]
    scaler = np.linalg.norm(worldLandmarks[9])
    worldLandmarks = worldLandmarks[1:] #the first indice contains [0,0,0] everytime
    worldLandmarks = np.reshape(worldLandmarks, (60,))
    if (scaler < 1e-6):
        return np.zeros_like(worldLandmarks)
    worldLandmarks = worldLandmarks / scaler
    return worldLandmarks
