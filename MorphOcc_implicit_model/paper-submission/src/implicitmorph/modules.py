import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import math

from implicitmorph import modules_baselines, utils

SINE_FACTOR = 30
SIGMA = 1e-3 #1e-4
VAR = 1


class SirenAutoDecoder(nn.Module):
    '''Siren auto-decoder network.'''

    def __init__(self, out_features=1, in_features=3, shape_dim=64, n_shapes=1,
                 mode='mlp', hidden_features=256, num_hidden_layers=3,
                 nonlinearity='sine', normalize_embeddings='none', use_amp=False):
        super().__init__()
        self.mode = mode
        self.use_amp = use_amp
        self.normalize_embeddings = normalize_embeddings

        # codes we want to learn
        self.means = nn.Parameter(torch.randn(n_shapes, shape_dim)*SIGMA, requires_grad=True)

        # Dictionary that maps nonlinearity name to the respective function, initialization, and, if applicable, special first-layer initialization scheme
        nls_and_inits = {'sine':(Sine(), sine_init, first_layer_sine_uniform_init),
                         'relu':(nn.ReLU(inplace=True), init_weights_normal, None)}
        nl, nl_weight_init, first_layer_init = nls_and_inits[nonlinearity]

        # Positional encoding
        if self.mode in ['nerf', 'fourier', 'sincos']:
            pes = {'nerf':PosEncodingNeRF, 'fourier':PosEncodingFourier, 'sincos':PosEncodingSinCos}
            self.positional_encoding = pes[self.mode](in_features=in_features)
            in_features = self.positional_encoding.out_dim

        # Net
        self.net = []
        self.net.append(nn.Sequential(
            nn.Linear(in_features+shape_dim, hidden_features), nl
        ))

        for _ in range(num_hidden_layers):
            self.net.append(nn.Sequential(
                nn.Linear(hidden_features, hidden_features), nl
            ))

        self.net.append(nn.Sequential(nn.Linear(hidden_features, out_features)))

        self.net = nn.Sequential(*self.net)
        if nl_weight_init is not None:
            self.net.apply(nl_weight_init)

        # Apply special initialization to first layer, if applicable.
        if first_layer_init is not None:
            self.net[0].apply(first_layer_init)

        print(self)


    def forward(self, model_input):
        with torch.cuda.amp.autocast(enabled=self.use_amp):
            ids = np.array(model_input['neuron_id'].detach().cpu(), ndmin=1)

            # Enables us to compute gradients w.r.t. coordinates
            coords_org = model_input['coords'].clone().detach().requires_grad_(True)
            coords = coords_org

            shape_embed = self.means
            if self.normalize_embeddings == 'feature-wise':
                shape_embed = shape_embed - shape_embed.mean(0)
                shape_embed = shape_embed / shape_embed.std(0)

            shape_codes = torch.stack([shape_embed[i].repeat(model_input['coords'].size(1),1) for i in np.array(model_input['neuron_id'].detach().cpu(), ndmin=1)])

            if self.mode in ['nerf', 'fourier', 'sincos']:
                coords = self.positional_encoding(coords)
            
            inp = torch.cat([shape_codes, coords], dim=2)
            output = self.net(inp)

            return {'model_out': output, 'neuron_ids': torch.Tensor(ids), 'means':shape_codes}



class Encoder(nn.Module):
    def __init__(self, encoder_channel, variational=True, w_var=1, w=1):
        super().__init__()

        self.variational = variational
        self.w_var = w_var
        self.w = w
        self.encoder_channel = encoder_channel

        if self.variational:
            self.hidden2mu = nn.Linear(self.encoder_channel, self.encoder_channel)
            self.hidden2logvar = nn.Linear(self.encoder_channel, self.encoder_channel)

    def reparameterize(self, mean, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps * std + mean

    def encode(self,x):
       hidden = self.inp2hidden(x)
       mu = self.hidden2mu(hidden)
       log_var = self.hidden2logvar(hidden)
       return mu,log_var

    def forward(self, input):
        if self.variational:
            mu, logvar = self.encode(input)
            hidden = self.reparameterize(mu,logvar) * self.w_var
            hidden_out = {'shape_code':hidden, 'mu':mu, 'logvar':logvar}
        else:
            hidden = self.inp2hidden(input) * self.w
            hidden_out = {'shape_code':hidden}
        return hidden_out


# https://github.com/lulutang0608/Point-BERT/blob/d7ffefd8ecdf6744647177fe77cc1b856a521685/models/dvae.py#L180
class PointnetEncoder(Encoder):   ## Embedding module
    def __init__(self, encoder_channel, variational=True, w_var=1e-3, w=1e-2):
        super().__init__(encoder_channel, variational, w_var, w)

        self.encoder_channel = encoder_channel

        self.first_conv = nn.Sequential(
            nn.Conv1d(3, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1)
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, self.encoder_channel, 1)
        )

    def inp2hidden(self, point_groups):
        '''
            old: point_groups : B G N 3 (batch, #patches, #points, 3)
            point_groups : B N 3 (batch, #points, 3)
            -----------------
            old: feature_global : B G C (batch, #vectors, #vector_dim)
            feature_global : B C (batch, #vector_dim)
        '''
        # bs, g, n , _ = point_groups.shape
        bs, n , _ = point_groups.shape

        # point_groups = point_groups.reshape(bs * g, n, 3)
        # encoder
        feature = self.first_conv(point_groups.transpose(2,1))  # BG 256 n
        feature_global = torch.max(feature,dim=2,keepdim=True)[0]  # BG 256 1
        feature = torch.cat([feature_global.expand(-1,-1,n), feature], dim=1)# BG 512 n
        feature = self.second_conv(feature) # BG 1024 n
        feature_global = torch.max(feature, dim=2, keepdim=False)[0] # BG 1024
        return feature_global #* 1e-2 #.reshape(bs, g, self.encoder_channel)


# https://github.com/WangYueFt/dgcnn/blob/master/pytorch/model.py
class DGCNNEncoder(Encoder):
    def __init__(self, emb_dims, k, variational=True, w_var=1e-3, w=1):#), output_channels=40):
        super().__init__(emb_dims, variational, w_var, w)
        self.k = k
        self.emb_dims = emb_dims

        # does not train with BatchNorm, loss does not decrease
        # self.bn1 = nn.BatchNorm2d(64)
        # self.bn2 = nn.BatchNorm2d(64)
        # self.bn3 = nn.BatchNorm2d(128)
        # self.bn4 = nn.BatchNorm2d(256)
        # self.bn5 = nn.BatchNorm1d(self.emb_dims)

        self.conv1 = nn.Sequential(nn.Conv2d(6, 64, kernel_size=1, bias=False),
                                #    self.bn1,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv2 = nn.Sequential(nn.Conv2d(64*2, 64, kernel_size=1, bias=False),
                                #    self.bn2,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv3 = nn.Sequential(nn.Conv2d(64*2, 128, kernel_size=1, bias=False),
                                #    self.bn3,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv4 = nn.Sequential(nn.Conv2d(128*2, 256, kernel_size=1, bias=False),
                                #    self.bn4,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv5 = nn.Sequential(nn.Conv1d(512, self.emb_dims, kernel_size=1, bias=False),
                                #    self.bn5,
                                   nn.LeakyReLU(negative_slope=0.2))
        # self.linear1 = nn.Linear(self.emb_dims*2, 512, bias=False)
        # self.bn6 = nn.BatchNorm1d(512)
        # self.dp1 = nn.Dropout(p=self.dropout)
        # self.linear2 = nn.Linear(512, 256)
        # self.bn7 = nn.BatchNorm1d(256)
        # self.dp2 = nn.Dropout(p=self.dropout)
        # self.linear3 = nn.Linear(256, output_channels)

    def knn(self, x, k):
        inner = -2*torch.matmul(x.transpose(2, 1), x)
        xx = torch.sum(x**2, dim=1, keepdim=True)
        pairwise_distance = -xx - inner - xx.transpose(2, 1)

        idx = pairwise_distance.topk(k=k, dim=-1)[1]   # (batch_size, num_points, k)
        return idx


    def get_graph_feature(self, x, k=20, idx=None):
        batch_size = x.size(0)
        num_points = x.size(2)
        x = x.view(batch_size, -1, num_points)
        if idx is None:
            idx = self.knn(x, k=k)   # (batch_size, num_points, k)
        # device = torch.device('cuda')

        idx_base = torch.arange(0, batch_size, device=x.device).view(-1, 1, 1)*num_points
        idx = idx + idx_base
        idx = idx.view(-1)

        _, num_dims, _ = x.size()

        x = x.transpose(2, 1).contiguous()   # (batch_size, num_points, num_dims)  -> (batch_size*num_points, num_dims) #   batch_size * num_points * k + range(0, batch_size*num_points)
        feature = x.view(batch_size*num_points, -1)[idx, :]
        feature = feature.view(batch_size, num_points, k, num_dims)
        x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)

        feature = torch.cat((feature-x, x), dim=3).permute(0, 3, 1, 2).contiguous()
        return feature

    def inp2hidden(self, x):
        x = x.permute(0, 2, 1)
        batch_size = x.size(0)
        x = self.get_graph_feature(x, k=self.k)
        x = self.conv1(x)
        x1 = x.max(dim=-1, keepdim=False)[0]

        x = self.get_graph_feature(x1, k=self.k)
        x = self.conv2(x)
        x2 = x.max(dim=-1, keepdim=False)[0]

        x = self.get_graph_feature(x2, k=self.k)
        x = self.conv3(x)
        x3 = x.max(dim=-1, keepdim=False)[0]

        x = self.get_graph_feature(x3, k=self.k)
        x = self.conv4(x)
        x4 = x.max(dim=-1, keepdim=False)[0]

        x = torch.cat((x1, x2, x3, x4), dim=1)

        x = self.conv5(x)
        x = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)
        # x2 = F.adaptive_avg_pool1d(x, 1).view(batch_size, -1)
        # x = torch.cat((x1, x2), 1)

        # x = F.leaky_relu(self.bn6(self.linear1(x)), negative_slope=0.2)
        # x = self.dp1(x)
        # x = F.leaky_relu(self.bn7(self.linear2(x)), negative_slope=0.2)
        # x = self.dp2(x)
        # x = self.linear3(x)
        return x


class SirenEncoder(Encoder):
    def __init__(self, shape_dim=64, hidden_features=256, num_hidden_layers=4, variational=True, w_var=1e-3, w=1e-3):
        super().__init__(shape_dim, variational, w_var, w)

        nl, nl_weight_init, first_layer_init = Sine(), sine_init, first_layer_sine_uniform_init

        # Net
        self.net = []
        self.net.append(nn.Sequential(
            nn.Linear(3, hidden_features), nl
        ))

        for _ in range(num_hidden_layers):
            self.net.append(nn.Sequential(
                nn.Linear(hidden_features, hidden_features), nl
            ))

        self.net.append(nn.Sequential(nn.Linear(hidden_features, shape_dim)))

        self.net = nn.Sequential(*self.net)
        
        self.net.apply(nl_weight_init)
        self.net[0].apply(first_layer_init)

    def inp2hidden(self, input):
        feature = self.net(input)
        feature_global = torch.max(feature, dim=1, keepdim=False)[0]
        return feature_global


class PointMAEEncoder(Encoder):
    def __init__(self, n_points=16384, shape_dim=256, trans_dim=384, encoder_dims=384, depth=12, drop_path_rate=0.1, num_heads=6,  variational=False, w_var=1e-3, w=1e-3):
        super().__init__(shape_dim, variational, w_var, w)

        # /usr/users/pede1/morphology/other_repos/Point-MAE/cfgs/cluster_neurons.yaml
        # model : {
        # NAME: Point_MAE,
        # group_size: 32,
        # num_group: 1024,
        # loss: cdl2,
        # transformer_config: {
        #     mask_ratio: 0.6,
        #     mask_type: 'rand',
        #     trans_dim: 384,
        #     encoder_dims: 384,
        #     depth: 12,
        #     drop_path_rate: 0.1,
        #     num_heads: 6,
        #     decoder_depth: 4,
        #     decoder_num_heads: 6,
        # },
        # }

        # npoints: 16384
        # nshapes: 957
        # total_bs : 10

        self.n_points = n_points

        self.group_divider = Group()
        self.encoder_masktransformer = EncoderMaskTransformer(encoder_channel = encoder_dims)

        self.pos_embed = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, trans_dim),
        )

        self.norm = nn.LayerNorm(trans_dim)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = TransformerEncoder(
            embed_dim = trans_dim,
            depth = depth,
            drop_path_rate = dpr,
            num_heads = num_heads,
        )

        self.cls_head_finetune = nn.Sequential(
                nn.Linear(trans_dim * 2, shape_dim),
                nn.BatchNorm1d(shape_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(shape_dim, shape_dim),
                nn.BatchNorm1d(shape_dim),
                # nn.ReLU(inplace=True),
                # nn.Dropout(0.5),
                # nn.Linear(256, self.cls_dim)
            )


    def inp2hidden(self, input):
        bs, N, _ = input.shape
        points = input.cuda()
        points = utils.fps(points, self.n_points)

        neighborhood, center = self.group_divider(points)
        group_input_tokens = self.encoder_masktransformer(neighborhood)  # B G N

        pos = self.pos_embed(center)
        # transformer
        x = self.blocks(group_input_tokens, pos)
        x = self.norm(group_input_tokens)
        # pool_glob_embed = x[:, 1:].max(1)[0]            # max pooling
        # pool_glob_embed = x[:, 1:].mean(1)[0]         # avg pooling
        # pool_glob_embed = x[:, 1:].reshape(bs, -1)        # concat part embeddings
        concat_f = torch.cat([x[:, 0], x[:, 1:].max(1)[0]], dim=-1) # concat cls token with max pooling patches
        pool_glob_embed = self.cls_head_finetune(concat_f)
        return pool_glob_embed


class Group(nn.Module):  # FPS + KNN
    def __init__(self, num_group=1024, group_size=32):
        super().__init__()
        from knn_cuda import KNN

        self.num_group = num_group
        self.group_size = group_size
        self.knn = KNN(k=self.group_size, transpose_mode=True)

    def forward(self, xyz):
        '''
            input: B N 3
            ---------------------------
            output: B G M 3
            center : B G 3
        '''
        batch_size, num_points, _ = xyz.shape
        # fps the centers out
        center = utils.fps(xyz, self.num_group) # B G 3
        # knn to get the neighborhood
        _, idx = self.knn(xyz, center) # B G M
        assert idx.size(1) == self.num_group
        assert idx.size(2) == self.group_size
        idx_base = torch.arange(0, batch_size, device=xyz.device).view(-1, 1, 1) * num_points
        idx = idx + idx_base
        idx = idx.view(-1)
        neighborhood = xyz.view(batch_size * num_points, -1)[idx, :]
        neighborhood = neighborhood.view(batch_size, self.num_group, self.group_size, 3).contiguous()
        # normalize
        neighborhood = neighborhood - center.unsqueeze(2)
        return neighborhood, center


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """
    def __init__(self, drop_prob: float = 0., scale_by_keep: bool = True):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        return self.drop_path(x, self.drop_prob, self.training, self.scale_by_keep)

    def extra_repr(self):
        return f'drop_prob={round(self.drop_prob,3):0.3f}'

    def drop_path(self, x, drop_prob: float = 0., training: bool = False, scale_by_keep: bool = True):
        """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).

        This is the same as the DropConnect impl I created for EfficientNet, etc networks, however,
        the original name is misleading as 'Drop Connect' is a different form of dropout in a separate paper...
        See discussion: https://github.com/tensorflow/tpu/issues/494#issuecomment-532968956 ... I've opted for
        changing the layer and argument names to 'drop path' rather than mix DropConnect as a layer name and use
        'survival rate' as the argument.

        """
        if drop_prob == 0. or not training:
            return x
        keep_prob = 1 - drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0 and scale_by_keep:
            random_tensor.div_(keep_prob)
        return x * random_tensor


## Transformers
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)

        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim=768, depth=4, num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0., drop_path_rate=0.):
        super().__init__()

        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path = drop_path_rate[i] if isinstance(drop_path_rate, list) else drop_path_rate
                )
            for i in range(depth)])

    def forward(self, x, pos):
        for _, block in enumerate(self.blocks):
            x = block(x + pos)
        return x


class EncoderMaskTransformer(nn.Module):   ## Embedding module
    def __init__(self, encoder_channel):
        super().__init__()
        self.encoder_channel = encoder_channel
        self.first_conv = nn.Sequential(
            nn.Conv1d(3, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1)
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, self.encoder_channel, 1)
        )

    def forward(self, point_groups):
        '''
            point_groups : B G N 3
            -----------------
            feature_global : B G C
        '''
        bs, g, n , _ = point_groups.shape
        point_groups = point_groups.reshape(bs * g, n, 3)
        # encoder
        feature = self.first_conv(point_groups.transpose(2,1))  # BG 256 n
        feature_global = torch.max(feature,dim=2,keepdim=True)[0]  # BG 256 1
        feature = torch.cat([feature_global.expand(-1,-1,n), feature], dim=1)# BG 512 n
        feature = self.second_conv(feature) # BG 1024 n
        feature_global = torch.max(feature, dim=2, keepdim=False)[0] # BG 1024
        return feature_global.reshape(bs, g, self.encoder_channel)


class Decoder(nn.Module):
    '''Siren auto-decoder network.'''

    def __init__(self, out_features=1, in_features=3, shape_dim=64,
                 mode='mlp', hidden_features=256, num_hidden_layers=3,
                 nonlinearity='sine', normalize_embeddings='none', use_amp=False):
        super().__init__()
        self.mode = mode
        self.use_amp = use_amp
        self.normalize_embeddings = normalize_embeddings

        # Dictionary that maps nonlinearity name to the respective function, initialization, and, if applicable, special first-layer initialization scheme
        nls_and_inits = {'sine':(Sine(), sine_init, first_layer_sine_uniform_init),
                         'relu':(nn.ReLU(inplace=True), init_weights_normal, None)}
        nl, nl_weight_init, first_layer_init = nls_and_inits[nonlinearity]

        # Positional encoding
        if self.mode in ['nerf', 'fourier', 'sincos']:
            pes = {'nerf':PosEncodingNeRF, 'fourier':PosEncodingFourier, 'sincos':PosEncodingSinCos}
            self.positional_encoding = pes[self.mode](in_features=in_features)
            in_features = self.positional_encoding.out_dim

        # Net
        self.net = []
        self.net.append(nn.Sequential(
            nn.Linear(in_features+shape_dim, hidden_features), nl
        ))

        for _ in range(num_hidden_layers):
            self.net.append(nn.Sequential(
                nn.Linear(hidden_features, hidden_features), nl
            ))

        self.net.append(nn.Sequential(nn.Linear(hidden_features, out_features)))

        self.net = nn.Sequential(*self.net)
        if nl_weight_init is not None:
            self.net.apply(nl_weight_init)

        # Apply special initialization to first layer, if applicable.
        if first_layer_init is not None:
            self.net[0].apply(first_layer_init)


    def forward(self, model_input):
        with torch.cuda.amp.autocast(enabled=self.use_amp):
            # Enables us to compute gradients w.r.t. coordinates
            coords_org = model_input['coords'].clone().detach().requires_grad_(True)
            coords = coords_org

            shape_embed = model_input['shape_codes']

            if self.normalize_embeddings == 'feature-wise':
                shape_embed = shape_embed - shape_embed.mean(0)
                shape_embed = shape_embed / shape_embed.std(0)

            shape_codes = torch.stack([shape_embed[i].repeat(model_input['coords'].size(1),1) for i in range(model_input['coords'].size(0))])

            if self.mode in ['nerf', 'fourier', 'sincos']:
                coords = self.positional_encoding(coords)

            inp = torch.cat([shape_codes, coords], dim=2)
            output = self.net(inp)

            return {'model_out': output, 'shape_codes':shape_codes}


class EncoderDecoder(nn.Module):
    def __init__(self, out_features=1, in_features=3, shape_dim=64,
                 mode='mlp', hidden_features=256, num_hidden_layers=3,
                 nonlinearity='sine', normalize_embeddings='none', encoder='pointnet',
                 k=20, variational=False, use_amp=False):

        super().__init__()

        self.variational = variational

        if encoder == 'pointnet':
            self.encoder = PointnetEncoder(encoder_channel=shape_dim, variational=variational)
        elif encoder == 'dgcnn':
            self.encoder = DGCNNEncoder(emb_dims=shape_dim, k=k, variational=variational)
        elif encoder == 'siren':
            self.encoder = SirenEncoder(shape_dim=shape_dim, variational=variational)
        elif encoder == 'pointmae':
            self.encoder = PointMAEEncoder(shape_dim=shape_dim, variational=variational)
        self.decoder = Decoder(nonlinearity=nonlinearity, mode=mode, in_features=in_features, out_features=out_features,hidden_features=hidden_features, num_hidden_layers=num_hidden_layers, shape_dim=shape_dim, normalize_embeddings=normalize_embeddings, use_amp=use_amp)

        # print(self)

    def forward(self, model_input):
        hidden_out = self.encoder(model_input['pointcloud'])
        model_input['shape_codes'] = hidden_out['shape_code']
        output = self.decoder(model_input)

        if self.variational:
            output['means'] = hidden_out['mu']
            output['logvars'] = hidden_out['logvar']

        return output
            

class Sine(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input):
        # See siren paper sec. 3.2, final paragraph, and supplement Sec. 1.5 for discussion of factor 30
        return torch.sin(SINE_FACTOR * input)

# INITIALIZATION

def init_weights_normal(m):
    if hasattr(m, 'weight'):
        nn.init.kaiming_normal_(m.weight, a=0.0, nonlinearity='relu', mode='fan_in')

def sine_init(m):
    with torch.no_grad():
        if hasattr(m, 'weight'):
            num_input = m.weight.size(-1)
            # See siren supplement Sec. 1.5 for discussion of factor 30
            m.weight.uniform_(-np.sqrt(6 / num_input) / SINE_FACTOR, np.sqrt(6 / num_input) / SINE_FACTOR)

def first_layer_sine_init(m):
    with torch.no_grad():
        if hasattr(m, 'weight'):
            num_input = m.weight.size(-1)
            # See siren paper sec. 3.2, final paragraph, and supplement Sec. 1.5 for discussion of factor 30
            m.weight.uniform_(-1 / num_input, 1 / num_input)

def first_layer_sine_uniform_init(m):
    with torch.no_grad():
        if hasattr(m, 'weight'):
            m.weight.uniform_(-1, 1)

# POSITIONAL ENCODING

class PosEncodingNeRF(nn.Module):
    '''
        Module to add positional encoding as in NeRF [Mildenhall et al. 2020].

        returns concatenation of original and encoded coordinates
    '''
    def __init__(self, in_features):
        super().__init__()

        self.in_features = in_features
        self.num_frequencies = 10
        self.out_dim = in_features + 2 * in_features * self.num_frequencies

    def forward(self, coords):
        coords = coords.view(coords.shape[0], -1, self.in_features)

        coords_pos_enc = coords
        for i in range(self.num_frequencies):
            for j in range(self.in_features):
                c = coords[..., j]

                sin = torch.unsqueeze(torch.sin((2 ** i) * np.pi * c), -1)
                cos = torch.unsqueeze(torch.cos((2 ** i) * np.pi * c), -1)

                coords_pos_enc = torch.cat((coords_pos_enc, sin, cos), axis=-1)

        return coords_pos_enc.reshape(coords.shape[0], -1, self.out_dim)


class PosEncodingFourier(nn.Module):
    '''
        Module to add positional encoding using Fourier Features [Tancik et al. 2020].

        returns concatenation of original and encoded coordinates
    '''
    def __init__(self, in_features):
        super().__init__()

        self.in_features = in_features

        self.num_frequencies = 10

        # b are the Fourier basis frequencies and a the corresponding Fourier series coefficients
        # a is 1 here
        self.b = nn.Parameter(torch.randn((self.num_frequencies, self.in_features)) * 10, requires_grad=False)

        self.out_dim = in_features + 2 * in_features * self.num_frequencies

    def input_mapping(x, B):
        '''https://github.com/tancik/fourier-feature-networks/blob/master/Demo.ipynb'''
        if B is None:
            return x
        else:
            x_proj = (2.*np.pi*x) @ B.T
            return np.concatenate([np.sin(x_proj), np.cos(x_proj)], axis=-1)

    def forward(self, coords):
        coords = coords.view(coords.shape[0], -1, self.in_features)

        B = self.b.to(coords.device)

        coords_pos_enc = coords
        for i in range(self.num_frequencies):
            for j in range(self.in_features):
                c = coords[..., j]

                sin = torch.unsqueeze(torch.sin(2 * np.pi * c * float(B[i,j])), -1)
                cos = torch.unsqueeze(torch.cos(2 * np.pi * c * float(B[i,j])), -1)

                coords_pos_enc = torch.cat((coords_pos_enc, sin, cos), axis=-1)

        return coords_pos_enc.reshape(coords.shape[0], -1, self.out_dim)


class PosEncodingSinCos(nn.Module):
    '''
        Module to add sinosoidal positional encoding
        important: value range of x must be considered. This configuration works best in [-100, 100].
        author: Timo Lueddecke
        https://github.com/ecker-lab/tracking/blob/3af2c4a95ce576c8c8a70e14ae8c810d62cbf451/tracklib/utilities.py#L182

        returns only encoded coordinates
    '''

    def __init__(self, in_features):
        super().__init__()

        self.in_features = in_features
        self.dim = 20       # dim//2 sin and dim//2 cos for each x,y,z

        self.out_dim = 2 * in_features * self.dim // 2

    def forward(self, coords):
        old_shape = coords.shape
        coords = coords.flatten()
        div_vec = torch.exp(torch.arange(0, self.dim, 2).to(coords.device) * (-math.log(10000.0) / self.dim))

        pe2 = torch.cat([
            torch.sin(coords[:,None] * div_vec[None, :]),
            torch.cos(coords[:,None] * div_vec[None, :]),
        ], dim=1)

        pe2 = pe2.view(old_shape + (self.dim,)).flatten(-2, -1)

        return pe2


class NeuronDecoder(torch.nn.Module):
    def __init__(self, opt, checkpoint_path):
        super().__init__()

        if opt.model == 'wiesner':
            self.module = modules_baselines.Wiesner2022DeepSDF(n_shapes=opt.n_shapes, shape_dim=opt.shape_dim, hidden_features=opt.hidden_features, num_hidden_layers=opt.num_hidden_layers)
        elif opt.model == 'encoder-decoder':
            self.module = EncoderDecoder(nonlinearity=opt.nonlinearity, mode=opt.mode, hidden_features=opt.hidden_features, num_hidden_layers=opt.num_hidden_layers, shape_dim=opt.shape_dim, normalize_embeddings=opt.normalize_embeddings, encoder=opt.encoder, variational=opt.variational, use_amp=opt.use_amp)
        elif opt.model == 'deepsdf':
            self.module = modules_baselines.DeepSDF(n_shapes=opt.n_shapes, hidden_features=opt.hidden_features, num_hidden_layers=opt.num_hidden_layers, shape_dim=opt.shape_dim)
        elif opt.model == 'occnet':
            self.module = modules_baselines.OccupancyNetwork(hidden_features=opt.hidden_features, shape_dim=opt.shape_dim)
        elif opt.model == 'occnet_unconditional':
            self.module = modules_baselines.OccupancyNetwork_unconditional(hidden_features=opt.hidden_features, shape_dim=opt.shape_dim)
        else:
            self.module = SirenAutoDecoder(nonlinearity=opt.nonlinearity, mode=opt.mode, n_shapes=opt.n_shapes, hidden_features=opt.hidden_features, num_hidden_layers=opt.num_hidden_layers, shape_dim=opt.shape_dim, normalize_embeddings=opt.normalize_embeddings, use_amp=opt.use_amp)

        model_state_dict = torch.load(checkpoint_path)['model']
        new_state_dict = {k.replace('module.',''):v for k,v in model_state_dict.items()}
        self.module.load_state_dict(new_state_dict)
        self.module.cuda()

    def forward(self, model_input):
        return self.module(model_input)