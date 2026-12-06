"""ResNet-18 audio encoder over the 4-channel spectrogram, and the prediction heads.

  localization_head            (features of one half + 4 IID features) -> absolute direction class, for t and t'
  relative_rotation_head       (features of t, t') -> direction class of the motion between them
  relative_translation_head    (features of t, t') -> idem
  rotation/translation_magnitude_head   (features of t, t') -> magnitude class
  dominant_side_head           (features of t) -> left / ambiguous / right
"""
import torch
import torch.nn as nn
from torchvision import models


def _mlp(d_in, d_hidden, d_out):
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.ReLU(), nn.Dropout(0.3), nn.Linear(d_hidden, d_out))


class SpatialAudioEncoder(nn.Module):
    def __init__(self, in_channels=4):
        super().__init__()
        self.resnet = models.resnet18(weights="IMAGENET1K_V1")
        self.resnet.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.feature_dim = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()

    def forward(self, x):
        return self.resnet(x)


class SpatialSoundLocalizationModel(nn.Module):
    def __init__(self, n_classes=32, in_channels=4):
        super().__init__()
        self.audio_encoder = SpatialAudioEncoder(in_channels=in_channels)
        d = self.audio_encoder.feature_dim
        self.localization_head = _mlp(d + 4, 512, n_classes)
        self.relative_rotation_head = _mlp(d * 2, 512, n_classes)
        self.relative_translation_head = _mlp(d * 2, 512, n_classes)
        self.rotation_magnitude_head = nn.Linear(d * 2, n_classes)
        self.translation_magnitude_head = nn.Linear(d * 2, n_classes)
        self.dominant_side_head = _mlp(d, 128, 3)

    def forward(self, spec_t, spec_t_prime, iid_energy=None, mean_iid_db=None, abs_mean_iid=None,
                iid_consistency=None):
        f_t, f_tp = self.audio_encoder(spec_t), self.audio_encoder(spec_t_prime)

        def feat(x):  # missing IID feature -> zeros
            if x is None:
                return torch.zeros(f_t.size(0), 1, device=f_t.device)
            return x.float().unsqueeze(1) if x.dim() == 1 else x.float()

        iid = torch.cat([feat(iid_energy), feat(mean_iid_db), feat(abs_mean_iid), feat(iid_consistency)], dim=1)
        both = torch.cat([f_t, f_tp], dim=1)
        return {"localization_t": self.localization_head(torch.cat([f_t, iid], dim=1)),
                "localization_t_prime": self.localization_head(torch.cat([f_tp, iid], dim=1)),
                "relative_rotation": self.relative_rotation_head(both),
                "relative_translation": self.relative_translation_head(both),
                "rotation_magnitude": self.rotation_magnitude_head(both),
                "translation_magnitude": self.translation_magnitude_head(both),
                "dominant_side": self.dominant_side_head(f_t)}
