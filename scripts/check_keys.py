import sys
import os
import torch

sys.path.insert(0, os.path.join(os.getcwd(), 'Meta_Ours'))
sys.path.insert(0, os.path.join(os.getcwd(), 'GMMamba/GMMamba'))
sys.path.insert(0, os.path.join(os.getcwd(), 'MambaMIL/MambaMIL'))

from models.basedmodel import build_basedmodel

model = build_basedmodel(1536)
state_dict = model.state_dict()
keys = list(state_dict.keys())
b_keys = [k for k in keys if '_b' in k]

if b_keys:
    print('PASS: Found bidirectional keys!')
    print('Sample keys:')
    for k in b_keys[:10]:
        print('  - ' + k)
else:
    print('FAIL: No bidirectional keys found.')
