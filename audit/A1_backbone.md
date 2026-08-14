# A1 — Xác minh backbone Mamba

**Thời điểm kiểm tra:** 2026-08-02  
**Phạm vi:** chỉ import module và quan sát class binding; không khởi tạo model, không load checkpoint, không dùng CUDA/training.

## Kết luận chặn

**Backbone thực tế của current worktree không phải SRMamba/BiMamba gốc.** Ở runtime native hiện tại, cả `Mamba`, `BiMamba`, và `SRMamba` đều trỏ đến class **`mamba_ssm.modules.mamba_simple.Mamba`**. `IMM_block` lại chỉ khởi tạo `BiMamba`, nên hai sequential blocks thực tế là `Mamba` thường.

Điều này là một **provenance blocker**: không được mô tả current executable architecture là “Sequence-Reordering Mamba (SRMamba)” hay “BiMamba” dựa trên tên biến. Cũng không được kết luận chắc rằng mọi run cũ dùng backbone khác chỉ từ date: old source đã import `mamba.mamba_ssm`, nhưng environment lịch sử không còn module đó trong environment hiện tại; chưa có per-run package version/commit provenance.

## 1. Module nào import được? Module nào có SRMamba thật?

Lệnh được chạy đúng theo yêu cầu:

```bash
python -c "
for name in ['mamba_ssm','mamba.mamba_ssm']:
    try:
        m=__import__(name, fromlist=['x'])
        print(f'{name}: OK | file={getattr(m,\"__file__\",\"?\")}')
        print('   co SRMamba?', hasattr(m,'SRMamba'), '| co BiMamba?', hasattr(m,'BiMamba'))
    except Exception as e:
        print(f'{name}: FAIL -> {type(e).__name__}: {e}')"
```

Output:

```text
mamba_ssm: OK | file=/opt/anaconda3/lib/python3.13/site-packages/mamba_ssm/__init__.py
   co SRMamba? False | co BiMamba? False
mamba.mamba_ssm: FAIL -> ModuleNotFoundError: No module named 'mamba'
```

| Câu hỏi | Trả lời |
|---|---|
| `mamba_ssm` import được? | **YES** — package hiện diện, nhưng root package không có `SRMamba` hoặc `BiMamba`. |
| `mamba.mamba_ssm` import được? | **NO** — `ModuleNotFoundError: No module named 'mamba'`. |
| Cái nào có SRMamba thật? | **Không có module nào trong environment hiện tại** chứng minh có class `SRMamba` thật. `mamba_ssm` chỉ expose `Mamba`; `mamba.mamba_ssm` không import được. |

Source current has native branch at `GMMamba/GMMamba/models/IMM.py:43-51`:

```python
else:
    try:
        from mamba_ssm import Mamba
        SRMamba = Mamba
        BiMamba = Mamba
    except ImportError:
        BiMamba = SRMambaFallback
        Mamba = SRMambaFallback
        SRMamba = SRMambaFallback
```

Hence the variable names do not prove algorithm identity: in the successful import case, both aliases are explicitly assigned to ordinary `Mamba`.

## 2. `SRMambaFallback` — toàn bộ class và bản chất

Full class from `GMMamba/GMMamba/models/IMM.py:9-36`:

```python
class SRMambaFallback(nn.Module):
    def __init__(self, d_model=512, d_state=None, d_conv=4, expand=2, **kwargs):
        super().__init__()
        hidden = int(d_model * expand)
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, hidden)
        self.dwconv = nn.Conv1d(
            hidden,
            hidden,
            kernel_size=d_conv,
            padding=d_conv // 2,
            groups=hidden
        )
        self.act = nn.GELU()
        self.out_proj = nn.Linear(hidden, d_model)

    def forward(self, x):
        residual = x
        seq_len = x.shape[1]
        x = self.norm(x)
        x = self.in_proj(x)
        x = x.transpose(1, 2)
        x = self.dwconv(x)
        x = x[..., :seq_len]
        x = x.transpose(1, 2)
        x = self.act(x)
        x = self.out_proj(x)
        return residual + x
```

**Nó là gì?** Fallback is a residual **depthwise Conv1d** block with LayerNorm → Linear expansion → depthwise Conv1d → GELU → Linear projection → residual. It is **not LSTM**, **not identity**, and **not an implementation of `mamba_ssm.Mamba`**. It is selected only when `MAMBA_BACKEND=fallback_conv` (`IMM.py:38-42`) or when import of `mamba_ssm.Mamba` throws `ImportError` (`:44-51`).

## 3. Runtime binding hiện tại

Lệnh chỉ import module:

```bash
PYTHONPATH=/home/minhtt/Gmmamba_ours/GMMamba/GMMamba python -c \
"import models.IMM as imm; print('IMM file:', imm.__file__); \
print('Mamba:', imm.Mamba.__name__, imm.Mamba.__module__); \
print('BiMamba:', imm.BiMamba.__name__, imm.BiMamba.__module__); \
print('SRMamba:', imm.SRMamba.__name__, imm.SRMamba.__module__)"
```

Output:

```text
IMM file: /home/minhtt/Gmmamba_ours/GMMamba/GMMamba/models/IMM.py
Mamba: Mamba mamba_ssm.modules.mamba_simple
BiMamba: Mamba mamba_ssm.modules.mamba_simple
SRMamba: Mamba mamba_ssm.modules.mamba_simple
```

**Answer:** at current native runtime, `SRMamba` is `Mamba` from `mamba_ssm.modules.mamba_simple`; it is neither an SRMamba class nor fallback.

## 4. Git state / chronology

`git status --porcelain=v1 -- GMMamba/GMMamba/models/IMM.py`:

```text
 M GMMamba/GMMamba/models/IMM.py
```

The replacement is an **uncommitted worktree modification**. `git log --follow --date=iso-strict --format=... -- GMMamba/GMMamba/models/IMM.py` reports only:

```text
65028b8c4def553a5b24adb225f941d724ecff71  2026-07-08T14:03:02+07:00  Claude  Snapshot pre-GRACE project state
```

The last committed version imports these symbols at `IMM.py:44-46` in `HEAD`:

```python
from mamba.mamba_ssm import SRMamba
from mamba.mamba_ssm import BiMamba
from mamba.mamba_ssm import Mamba
```

The current uncommitted diff replaces the imports with aliases, as shown in Mục 1. The code change itself has **no commit date**; `git log` cannot date uncommitted edits. The only defensible date is the last committed IMM snapshot: **2026-07-08 14:03:02+07:00**.

**Do runs before that date use another backbone? UNKNOWN.** Source version before that commit attempted to import the project-local SRMamba/BiMamba implementation, but actual historical runtime depends on the environment at the time; no run-level `pip freeze`, package path, import log, or checkpoint architecture metadata was found in this A1-only check. A pre-change run could have used real SRMamba/BiMamba if that package existed then, or could have failed/fallen back depending on the historical source/environment. Do not infer more.

## 5. Actual call sites: SRMamba vs Mamba vs BiMamba

`IMM_block.__init__` creates only `BiMamba` instances, not `SRMamba` or `Mamba` directly:

```python
self.BiMamba1 = nn.Sequential(
                nn.LayerNorm(512),
                BiMamba(
                    d_model=512,
                    d_state=16,
                    d_conv=4,
                    expand=2,
                ))
```

Source: `GMMamba/GMMamba/models/IMM.py:90-97`.

Second block is the same pattern at `IMM.py:104-111`. Forward executes these two `BiMamba` blocks at `IMM.py:131-133` and `:149-151`:

```python
h_0 = self.BiMamba1[0](h_orgin)
h_1 = self.BiMamba1[1](h_0)
BiMamba1_h_orgin = h_1 + h_orgin
...
filtered_h_0 = self.BiMamba2[0](filtered_h)
filtered_h_1 = self.BiMamba2[1](filtered_h_0)
BiMamba2_h = filtered_h_1 + filtered_h
```

There is **no direct `SRMamba(...)` call** and **no direct `Mamba(...)` call** elsewhere in `IMM.py`; `SRMamba`/`Mamba` exist only as module-level bindings for this file. Default backend is native because `mamba_backend = os.environ.get("MAMBA_BACKEND", "native")` at `IMM.py:7`. Therefore default current config resolves `BiMamba` to ordinary `mamba_ssm.Mamba`, as runtime proof above shows.

## Required action before A2

Do **not** claim MambaMIL SRMamba/sequence-reordering architecture for current executable code. Resolve or explicitly freeze the intended Mamba implementation and record package path/version in provenance before any new comparative training. This is blocking provenance, not a request to modify `IMM.py` in this task.
