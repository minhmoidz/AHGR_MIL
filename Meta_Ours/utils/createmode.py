
import torch

from models.classmodel import ClassMultiMILTransformer as ClassMMILT
from utils.utils import make_parse
from models.CSS import CSS_block ,Memory
from models.IMM import IMM_block





def create_model(args, device=None):

    # Preserve the historical CUDA default while allowing CPU/test environments.
    if device is None:
        device = getattr(args, "device", None)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    # NOTE: IMM_block does NOT accept reweight_alpha/reweight_beta.
    # AHGR reweighting is applied in core_ours.py AFTER the IMM forward pass.
    model = IMM_block(in_dim=args.in_chans, n_classes=args.n_classes, dropout=args.drop_out,
                      act='gelu', layer=args.mambamil_layer, mask_ratio=args.mask_ratio)
    basedmodel = model.to(device)
    super_token_model = CSS_block(dim=512, n_classes=args.n_classes, n_iter=1).to(device)
    classifymodel = ClassMMILT(args).to(device)
    memory = Memory()
    

    
    
    assert basedmodel is not None, "creating model failed. "
    print(f"basedmodel Total params: {sum(p.numel() for p in basedmodel.parameters()) / 1e6:.2f}M")
    print(f"classifymodel Total params: {sum(p.numel() for p in classifymodel.parameters()) / 1e6:.2f}M")
    return basedmodel,classifymodel,memory,super_token_model


if __name__ == "__mian__":
    
    args = make_parse()
    create_model(args)
