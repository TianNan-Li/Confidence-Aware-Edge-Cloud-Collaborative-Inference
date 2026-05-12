# Data Preparation

This repository does not redistribute datasets. Please obtain each dataset
from its official source or from the owner of the dataset, then place files
under the paths below.

## Expected Layout

```text
data/
├─ radioml/
│  └─ RML2016.10a_dict_optimized.pkl
├─ link11/
│  └─ link11_route_two_receivers_data.pkl
└─ lora_rffi_osu/
   └─ raw/
      ├─ Device1/
      ├─ Device2/
      ├─ Device3/
      ├─ Device4/
      └─ Device5/
```

## RadioML2016.10A

The RadioML2016.10A dataset is used for modulation recognition experiments.
The paper experiments use the SNR range 10--18 dB and 11 modulation classes.

Expected path:

```text
data/radioml/RML2016.10a_dict_optimized.pkl
```

## Link11

The Link11 dataset used in the paper may be subject to separate distribution
constraints. If you cannot redistribute it, keep only the loader and training
scripts public and provide the dataset on request when allowed.

Expected path:

```text
data/link11/link11_route_two_receivers_data.pkl
```

## LoRa RFFI

Place the LoRa RFFI OSU data under:

```text
data/lora_rffi_osu/
```

The loader expects per-device raw IQ files under `raw/Device*/`.
