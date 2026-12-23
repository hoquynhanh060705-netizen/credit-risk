"""Small DeepSets and parameter-matched aggregate control; CPU supported."""
import random

import numpy as np
import torch
from torch import nn

from credit_risk.experiments.previous_set_data import CATEGORICAL, BOOLEAN, NUMERIC, AGGREGATES, packed_batch


def seed_everything(seed,threads=2,cpu_flush_denormal=True):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(threads)
    # Avoid CPU subnormal slow paths in decaying optimizer moments. This is a
    # fixed numerical setting, never selected using validation performance.
    torch.set_flush_denormal(cpu_flush_denormal)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True


class PreviousDeepSets(nn.Module):
    def __init__(self,cardinalities,width=32,dropout=0.0):
        super().__init__()
        self.embeddings=nn.ModuleList([nn.Embedding(n,4) for n in cardinalities])
        inputs=len(NUMERIC)*2+len(cardinalities)*4
        self.encoder=nn.Sequential(nn.Linear(inputs,width),nn.ReLU(),nn.Dropout(dropout),nn.Linear(width,32),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(66,32),nn.ReLU(),nn.Dropout(dropout),nn.Linear(32,1))

    def forward(self,numeric,categorical,mask,count):
        encoded=numeric.new_zeros((*mask.shape,32))
        if mask.any():
            category=categorical[mask]
            embedding=torch.cat([layer(category[:,i]) for i,layer in enumerate(self.embeddings)],dim=-1)
            encoded[mask]=self.encoder(torch.cat([numeric[mask],embedding],dim=-1))
        mean=encoded.sum(dim=1)/count.clamp_min(1).unsqueeze(-1)
        maximum=encoded.masked_fill(~mask.unsqueeze(-1),-torch.inf).amax(dim=1)
        maximum=torch.where((count>0).unsqueeze(-1),maximum,torch.zeros_like(maximum))
        pooled=torch.cat([mean,maximum,torch.log1p(count).unsqueeze(-1),(count>0).float().unsqueeze(-1)],dim=-1)
        return self.head(pooled).squeeze(-1)


class AggregateControl(nn.Module):
    def __init__(self,target_parameters,dropout=0.0):
        super().__init__()
        inputs=len(AGGREGATES)*2
        # Parameters: (inputs+33)*width + 65, including all biases.
        self.width=max(1,round((target_parameters-65)/(inputs+33)))
        self.network=nn.Sequential(nn.Linear(inputs,self.width),nn.ReLU(),nn.Dropout(dropout),
                                   nn.Linear(self.width,32),nn.ReLU(),nn.Linear(32,1))

    def forward(self,aggregate):
        return self.network(aggregate).squeeze(-1)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def make_model(kind,configuration,preprocessing):
    cardinalities=[len(preprocessing['vocabulary'][p])+2 for p in CATEGORICAL+BOOLEAN]
    reference=PreviousDeepSets(cardinalities,configuration['width'],configuration['dropout'])
    if kind=='B':
        return reference
    model=AggregateControl(parameter_count(reference),configuration['dropout'])
    if abs(parameter_count(model)/parameter_count(reference)-1)>0.02:
        raise ValueError('Control parameter budget differs by more than 2%')
    return model


def batch_logits(model,kind,data,indices,device):
    if kind=='C':
        return model(torch.from_numpy(data['aggregate'][indices]).to(device))
    numeric,categorical,mask,count=packed_batch(data,indices)
    return model(torch.from_numpy(numeric).to(device),torch.from_numpy(categorical).to(device),
                 torch.from_numpy(mask).to(device),torch.from_numpy(count).to(device))


def predict(model,kind,data,batch_size=512,device='cpu'):
    model.eval()
    scores=np.empty(len(data['y']),dtype=np.float64)
    with torch.no_grad():
        for start in range(0,len(scores),batch_size):
            indices=np.arange(start,min(start+batch_size,len(scores)))
            scores[indices]=torch.sigmoid(batch_logits(model,kind,data,indices,device)).cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite model predictions')
    return scores
