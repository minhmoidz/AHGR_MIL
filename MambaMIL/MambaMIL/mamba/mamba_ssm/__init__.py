__version__ = "1.1.2"

from mamba.mamba_ssm.ops.selective_scan_interface import selective_scan_fn, mamba_inner_fn
from mamba.mamba_ssm.modules.mamba_simple import Mamba
# Optional language-model head import disabled for WSI baselines.
# It is not needed by GMMamba/MambaMIL classification runners and can break
# with newer pip-installed mamba_ssm versions where Block is no longer exported.
try:
    from mamba.mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
except Exception as e:
    MambaLMHeadModel = None

from mamba.mamba_ssm.modules.srmamba import SRMamba
from mamba.mamba_ssm.modules.bimamba import BiMamba