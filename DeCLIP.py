import warnings
import torch
from torch import nn
import clip
import torch.nn.functional as F
warnings.filterwarnings("ignore")


class ResMLP(nn.Module):
    def __init__(self, in_dim, latent_dim, out_dim, activation, drop_rate=0.5, repeat=0, scale=1) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, latent_dim, bias=True)
        self.activation = activation()
        self.dropout = nn.Dropout(p=drop_rate)
        self.projection = self.__zero_initial(nn.Linear(latent_dim, out_dim, bias=False))
        self.scale = scale

        self.repeat = repeat
        if repeat > 0:
            self.latent_linear = nn.Sequential(
                *[nn.Sequential(*[activation(), nn.Linear(latent_dim, latent_dim, bias=True)])
                  for _ in range(repeat)])
        self.out_dim = out_dim
        self.down_sample = not (in_dim == out_dim)

    def __zero_initial(self, module):
        for p in module.parameters():
            p.detach().zero_()
        return module

    def __downsample_nn(self, x):
        bs = x.shape[0]
        x = x.unsqueeze(1)
        x = F.interpolate(x, self.out_dim, mode='nearest')
        return x.view([bs, self.out_dim])

    def forward(self, x):
        out = self.activation(x)
        out = self.dropout(out)
        out = self.linear(out)
        if self.repeat > 0:
            out = self.latent_linear(out)
        out = self.projection(out)
        out = out * self.scale
        if self.down_sample:
            x = self.__downsample_nn(x)
        return out + x


class Decouple_CLIP(nn.Module):
    def __init__(self):
        super(Decouple_CLIP, self).__init__()
        model, preprocess = clip.load("ViT-B/16")

        model.eval()
        self.encoder_image = model.visual.float()

        for param in self.encoder_image.parameters():
            param.requires_grad = False

        self.encoder_text = model.encode_text
        self.projector_Semantic = ResMLP(in_dim=512, latent_dim=1024, out_dim=512, repeat=0, activation=torch.nn.SiLU)
        self.projector_Perceptual = ResMLP(in_dim=512, latent_dim=1024, out_dim=512, repeat=0, activation=torch.nn.SiLU)


    def InfoNCE(self, q1, q2, k1, k2, batch_size, T):
        l_pos1 = torch.einsum('nc,nc->n', [q1, k2]).unsqueeze(-1)  # N*1
        l_pos2 = torch.einsum('nc,nc->n', [q2, k1]).unsqueeze(-1)
        logits1 = torch.zeros((batch_size, batch_size)).cuda()
        logits2 = torch.zeros((batch_size, batch_size)).cuda()
        for i in range(batch_size):
            k_neg1 = torch.cat((k2[0:i, :], k2[i + 1:, :]))
            k_neg2 = torch.cat((k1[0:i, :], k1[i + 1:, :]))

            i_neg1 = torch.einsum('c,ck->k', [q1[i], torch.t(k_neg1)])  # 1*(N-1)
            i_neg2 = torch.einsum('c,ck->k', [q2[i], torch.t(k_neg2)])  # 1*(N-1)

            logits1[i] = (torch.cat([torch.unsqueeze(l_pos1[i], 0), torch.unsqueeze(i_neg1, 0)], dim=1))
            logits2[i] = (torch.cat([torch.unsqueeze(l_pos2[i], 0), torch.unsqueeze(i_neg2, 0)], dim=1))
        logits1 /= T
        logits2 /= T
        labels = torch.zeros(l_pos1.shape[0], dtype=torch.long).cuda()
        return logits1, logits2, labels

    def forward(self, image, S_text, P_text, batch_size, T):
        image_feature = self.encoder_image(image)
        S_text_feature = self.encoder_text(S_text)
        P_text_feature = self.encoder_text(P_text)

        S_image_feature = self.projector_Semantic(image_feature)
        P_image_feature = self.projector_Perceptual(image_feature)

        q1_S = nn.functional.normalize(S_image_feature, dim=1)
        q2_S = nn.functional.normalize(S_text_feature, dim=1)
        k1_S = q1_S
        k2_S = q2_S

        logits1_S, logits2_S, labels_S = self.InfoNCE(q1_S, q2_S, k1_S, k2_S, batch_size, T)

        q1_P = nn.functional.normalize(P_image_feature, dim=1)
        q2_P = nn.functional.normalize(P_text_feature, dim=1)
        k1_P = q1_P
        k2_P = q2_P

        logits1_P, logits2_P, labels_P = self.InfoNCE(q1_P, q2_P, k1_P, k2_P, batch_size, T)

        return logits1_S, logits2_S, labels_S, logits1_P, logits2_P, labels_P


if __name__ == '__main__':
    model = Decouple_CLIP()
    model.load_state_dict(torch.load('./DeCLIP_ViTB16.pt'))
    print(model)