import numpy as np

ANT_PRESET_MEAN = np.array([
    0.00486117, 0.011312, 0.7022248, 0.8454677, -0.00102548, -0.00300276,
    0.00311523, -0.00139029, 0.8607109, -0.00185301, -0.8556998, 0.00343217,
    -0.8585605, -0.00109082, 0.8558013, 0.00278213, 0.00618173, -0.02584622,
    -0.00599026, -0.00379596, 0.00526138, -0.0059213, 0.27686235, 0.00512205,
    -0.27617684, -0.0033233, -0.2766923, 0.00268359, 0.27756855
], dtype=np.float32)

ANT_PRESET_STD = np.array([
    0.62473416, 0.61958003, 0.1717569, 0.28629342, 0.20020866, 0.20572574,
    0.34922406, 0.40098143, 0.3114514, 0.4024826, 0.31057045, 0.40343934,
    0.3110796, 0.40245822, 0.31100526, 0.81786263, 0.8166509, 0.9870919,
    1.7525449, 1.7468817, 1.8596431, 4.502961, 4.4070187, 4.522444,
    4.3518476, 4.5105968, 4.3704205, 4.5175962, 4.3704395
], dtype=np.float32)

def get_normalizer_preset(name: str):
    if name == 'ant_preset':
        return ANT_PRESET_MEAN, ANT_PRESET_STD
    raise NotImplementedError(name)

class PresetNormalizer:
    def __init__(self, mean, std):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)

    def normalize(self, x):
        return ((x - self.mean) / (self.std + 1e-8)).astype(np.float32)