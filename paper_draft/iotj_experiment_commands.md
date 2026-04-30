# IoT-J Experiment Commands

Run these commands in PowerShell from `D:\轻量化`.

## Link11 Additional Thresholds

```powershell
python edge_cloud_complete_experiment\real_deploy\edge_client.py `
  --dataset_type link11 `
  --num_classes 7 `
  --data_path D:\轻量化\数据集\link11_route_two_receivers_data.pkl `
  --edge_model_path D:\轻量化\project\result\complex_complex_resnet50_link11_20251213_131132\kd_trained_models\client_001_kd_model.pth `
  --cloud_url http://127.0.0.1:8000 `
  --threshold 0.7 `
  --batch_size 32 `
  --cloud_flush_size 32 `
  --max_pending_cloud 4 `
  --num_batches 0 `
  --save_path D:\轻量化\real_deploy_results_link11_full_t700_async32
```

```powershell
python edge_cloud_complete_experiment\real_deploy\edge_client.py `
  --dataset_type link11 `
  --num_classes 7 `
  --data_path D:\轻量化\数据集\link11_route_two_receivers_data.pkl `
  --edge_model_path D:\轻量化\project\result\complex_complex_resnet50_link11_20251213_131132\kd_trained_models\client_001_kd_model.pth `
  --cloud_url http://127.0.0.1:8000 `
  --threshold 0.85 `
  --batch_size 32 `
  --cloud_flush_size 32 `
  --max_pending_cloud 4 `
  --num_batches 0 `
  --save_path D:\轻量化\real_deploy_results_link11_full_t850_async32
```

```powershell
python edge_cloud_complete_experiment\real_deploy\edge_client.py `
  --dataset_type link11 `
  --num_classes 7 `
  --data_path D:\轻量化\数据集\link11_route_two_receivers_data.pkl `
  --edge_model_path D:\轻量化\project\result\complex_complex_resnet50_link11_20251213_131132\kd_trained_models\client_001_kd_model.pth `
  --cloud_url http://127.0.0.1:8000 `
  --threshold 0.975 `
  --batch_size 32 `
  --cloud_flush_size 32 `
  --max_pending_cloud 4 `
  --num_batches 0 `
  --save_path D:\轻量化\real_deploy_results_link11_full_t975_async32
```

## Link11 Noise Robustness

```powershell
python edge_cloud_complete_experiment\real_deploy\edge_client.py `
  --dataset_type link11 `
  --num_classes 7 `
  --data_path D:\轻量化\数据集\link11_route_two_receivers_data.pkl `
  --edge_model_path D:\轻量化\project\result\complex_complex_resnet50_link11_20251213_131132\kd_trained_models\client_001_kd_model.pth `
  --cloud_url http://127.0.0.1:8000 `
  --threshold 0.95 `
  --batch_size 32 `
  --cloud_flush_size 32 `
  --max_pending_cloud 4 `
  --num_batches 0 `
  --save_path D:\轻量化\real_deploy_results_link11_full_t095_noise20db_async32 `
  --add_noise `
  --noise_type awgn `
  --noise_snr_db 20
```

```powershell
python edge_cloud_complete_experiment\real_deploy\edge_client.py `
  --dataset_type link11 `
  --num_classes 7 `
  --data_path D:\轻量化\数据集\link11_route_two_receivers_data.pkl `
  --edge_model_path D:\轻量化\project\result\complex_complex_resnet50_link11_20251213_131132\kd_trained_models\client_001_kd_model.pth `
  --cloud_url http://127.0.0.1:8000 `
  --threshold 0.95 `
  --batch_size 32 `
  --cloud_flush_size 32 `
  --max_pending_cloud 4 `
  --num_batches 0 `
  --save_path D:\轻量化\real_deploy_results_link11_full_t095_noise15db_async32 `
  --add_noise `
  --noise_type awgn `
  --noise_snr_db 15
```

```powershell
python edge_cloud_complete_experiment\real_deploy\edge_client.py `
  --dataset_type link11 `
  --num_classes 7 `
  --data_path D:\轻量化\数据集\link11_route_two_receivers_data.pkl `
  --edge_model_path D:\轻量化\project\result\complex_complex_resnet50_link11_20251213_131132\kd_trained_models\client_001_kd_model.pth `
  --cloud_url http://127.0.0.1:8000 `
  --threshold 0.95 `
  --batch_size 32 `
  --cloud_flush_size 32 `
  --max_pending_cloud 4 `
  --num_batches 0 `
  --save_path D:\轻量化\real_deploy_results_link11_full_t095_noise10db_async32 `
  --add_noise `
  --noise_type awgn `
  --noise_snr_db 10
```

```powershell
python edge_cloud_complete_experiment\real_deploy\edge_client.py `
  --dataset_type link11 `
  --num_classes 7 `
  --data_path D:\轻量化\数据集\link11_route_two_receivers_data.pkl `
  --edge_model_path D:\轻量化\project\result\complex_complex_resnet50_link11_20251213_131132\kd_trained_models\client_001_kd_model.pth `
  --cloud_url http://127.0.0.1:8000 `
  --threshold 0.95 `
  --batch_size 32 `
  --cloud_flush_size 32 `
  --max_pending_cloud 4 `
  --num_batches 0 `
  --save_path D:\轻量化\real_deploy_results_link11_full_t095_noise5db_async32 `
  --add_noise `
  --noise_type awgn `
  --noise_snr_db 5
```

## Link11 Flush Size Sensitivity

```powershell
python edge_cloud_complete_experiment\real_deploy\edge_client.py `
  --dataset_type link11 `
  --num_classes 7 `
  --data_path D:\轻量化\数据集\link11_route_two_receivers_data.pkl `
  --edge_model_path D:\轻量化\project\result\complex_complex_resnet50_link11_20251213_131132\kd_trained_models\client_001_kd_model.pth `
  --cloud_url http://127.0.0.1:8000 `
  --threshold 0.95 `
  --batch_size 32 `
  --cloud_flush_size 8 `
  --max_pending_cloud 4 `
  --num_batches 0 `
  --save_path D:\轻量化\real_deploy_results_link11_full_t095_async8
```

```powershell
python edge_cloud_complete_experiment\real_deploy\edge_client.py `
  --dataset_type link11 `
  --num_classes 7 `
  --data_path D:\轻量化\数据集\link11_route_two_receivers_data.pkl `
  --edge_model_path D:\轻量化\project\result\complex_complex_resnet50_link11_20251213_131132\kd_trained_models\client_001_kd_model.pth `
  --cloud_url http://127.0.0.1:8000 `
  --threshold 0.95 `
  --batch_size 32 `
  --cloud_flush_size 16 `
  --max_pending_cloud 4 `
  --num_batches 0 `
  --save_path D:\轻量化\real_deploy_results_link11_full_t095_async16
```

```powershell
python edge_cloud_complete_experiment\real_deploy\edge_client.py `
  --dataset_type link11 `
  --num_classes 7 `
  --data_path D:\轻量化\数据集\link11_route_two_receivers_data.pkl `
  --edge_model_path D:\轻量化\project\result\complex_complex_resnet50_link11_20251213_131132\kd_trained_models\client_001_kd_model.pth `
  --cloud_url http://127.0.0.1:8000 `
  --threshold 0.95 `
  --batch_size 32 `
  --cloud_flush_size 64 `
  --max_pending_cloud 4 `
  --num_batches 0 `
  --save_path D:\轻量化\real_deploy_results_link11_full_t095_async64
```

## Link11 Pending Request Sensitivity

```powershell
python edge_cloud_complete_experiment\real_deploy\edge_client.py `
  --dataset_type link11 `
  --num_classes 7 `
  --data_path D:\轻量化\数据集\link11_route_two_receivers_data.pkl `
  --edge_model_path D:\轻量化\project\result\complex_complex_resnet50_link11_20251213_131132\kd_trained_models\client_001_kd_model.pth `
  --cloud_url http://127.0.0.1:8000 `
  --threshold 0.95 `
  --batch_size 32 `
  --cloud_flush_size 32 `
  --max_pending_cloud 1 `
  --num_batches 0 `
  --save_path D:\轻量化\real_deploy_results_link11_full_t095_async32_p1
```

```powershell
python edge_cloud_complete_experiment\real_deploy\edge_client.py `
  --dataset_type link11 `
  --num_classes 7 `
  --data_path D:\轻量化\数据集\link11_route_two_receivers_data.pkl `
  --edge_model_path D:\轻量化\project\result\complex_complex_resnet50_link11_20251213_131132\kd_trained_models\client_001_kd_model.pth `
  --cloud_url http://127.0.0.1:8000 `
  --threshold 0.95 `
  --batch_size 32 `
  --cloud_flush_size 32 `
  --max_pending_cloud 2 `
  --num_batches 0 `
  --save_path D:\轻量化\real_deploy_results_link11_full_t095_async32_p2
```

```powershell
python edge_cloud_complete_experiment\real_deploy\edge_client.py `
  --dataset_type link11 `
  --num_classes 7 `
  --data_path D:\轻量化\数据集\link11_route_two_receivers_data.pkl `
  --edge_model_path D:\轻量化\project\result\complex_complex_resnet50_link11_20251213_131132\kd_trained_models\client_001_kd_model.pth `
  --cloud_url http://127.0.0.1:8000 `
  --threshold 0.95 `
  --batch_size 32 `
  --cloud_flush_size 32 `
  --max_pending_cloud 8 `
  --num_batches 0 `
  --save_path D:\轻量化\real_deploy_results_link11_full_t095_async32_p8
```

## Link11 Sync Ablation at Threshold 0.95

```powershell
python edge_cloud_complete_experiment\real_deploy\edge_client.py `
  --dataset_type link11 `
  --num_classes 7 `
  --data_path D:\轻量化\数据集\link11_route_two_receivers_data.pkl `
  --edge_model_path D:\轻量化\project\result\complex_complex_resnet50_link11_20251213_131132\kd_trained_models\client_001_kd_model.pth `
  --cloud_url http://127.0.0.1:8000 `
  --threshold 0.95 `
  --batch_size 32 `
  --cloud_flush_size 32 `
  --max_pending_cloud 4 `
  --num_batches 0 `
  --save_path D:\轻量化\real_deploy_results_link11_full_t095_sync32 `
  --sync_cloud
```

## RML2016 SNR Split Experiments

```powershell
python edge_cloud_complete_experiment\real_deploy\edge_client.py `
  --dataset_type rml2016 `
  --num_classes 6 `
  --data_path D:\轻量化\数据集\rml2016_style_fixed_SNR6-18dB.pkl `
  --edge_model_path D:\轻量化\project\result\complex_complex_resnet50_rml2016_20251212_105404\kd_trained_models\client_001_kd_model.pth `
  --cloud_url http://127.0.0.1:8000 `
  --threshold 0.95 `
  --batch_size 32 `
  --cloud_flush_size 32 `
  --max_pending_cloud 4 `
  --num_batches 0 `
  --save_path D:\轻量化\real_deploy_results_rml2016_snr6_10_t095_async32 `
  --radioml_snr_min 6 `
  --radioml_snr_max 10
```

```powershell
python edge_cloud_complete_experiment\real_deploy\edge_client.py `
  --dataset_type rml2016 `
  --num_classes 6 `
  --data_path D:\轻量化\数据集\rml2016_style_fixed_SNR6-18dB.pkl `
  --edge_model_path D:\轻量化\project\result\complex_complex_resnet50_rml2016_20251212_105404\kd_trained_models\client_001_kd_model.pth `
  --cloud_url http://127.0.0.1:8000 `
  --threshold 0.95 `
  --batch_size 32 `
  --cloud_flush_size 32 `
  --max_pending_cloud 4 `
  --num_batches 0 `
  --save_path D:\轻量化\real_deploy_results_rml2016_snr10_14_t095_async32 `
  --radioml_snr_min 10 `
  --radioml_snr_max 14
```

```powershell
python edge_cloud_complete_experiment\real_deploy\edge_client.py `
  --dataset_type rml2016 `
  --num_classes 6 `
  --data_path D:\轻量化\数据集\rml2016_style_fixed_SNR6-18dB.pkl `
  --edge_model_path D:\轻量化\project\result\complex_complex_resnet50_rml2016_20251212_105404\kd_trained_models\client_001_kd_model.pth `
  --cloud_url http://127.0.0.1:8000 `
  --threshold 0.95 `
  --batch_size 32 `
  --cloud_flush_size 32 `
  --max_pending_cloud 4 `
  --num_batches 0 `
  --save_path D:\轻量化\real_deploy_results_rml2016_snr14_18_t095_async32 `
  --radioml_snr_min 14 `
  --radioml_snr_max 18
```

## Radar Minimum Matrix, Run Only After Radar .mat Exists

```powershell
python edge_cloud_complete_experiment\real_deploy\edge_client.py `
  --dataset_type radar `
  --num_classes 7 `
  --data_path D:\轻量化\数据集\Radar Emitter Individual Identification\dataGen\RadarDataset_20251124_144839_161000samples_Repeat1.mat `
  --edge_model_path D:\轻量化\project\result\complex_complex_resnet50_radar_20251124_180624\kd_trained_models\client_001_kd_model.pth `
  --cloud_url http://127.0.0.1:8000 `
  --threshold 1.01 `
  --batch_size 32 `
  --cloud_flush_size 32 `
  --max_pending_cloud 4 `
  --num_batches 0 `
  --save_path D:\轻量化\real_deploy_results_radar_full_t101_async32
```

```powershell
python edge_cloud_complete_experiment\real_deploy\edge_client.py `
  --dataset_type radar `
  --num_classes 7 `
  --data_path D:\轻量化\数据集\Radar Emitter Individual Identification\dataGen\RadarDataset_20251124_144839_161000samples_Repeat1.mat `
  --edge_model_path D:\轻量化\project\result\complex_complex_resnet50_radar_20251124_180624\kd_trained_models\client_001_kd_model.pth `
  --cloud_url http://127.0.0.1:8000 `
  --threshold 0.8 `
  --batch_size 32 `
  --cloud_flush_size 32 `
  --max_pending_cloud 4 `
  --num_batches 0 `
  --save_path D:\轻量化\real_deploy_results_radar_full_t080_async32
```

```powershell
python edge_cloud_complete_experiment\real_deploy\edge_client.py `
  --dataset_type radar `
  --num_classes 7 `
  --data_path D:\轻量化\数据集\Radar Emitter Individual Identification\dataGen\RadarDataset_20251124_144839_161000samples_Repeat1.mat `
  --edge_model_path D:\轻量化\project\result\complex_complex_resnet50_radar_20251124_180624\kd_trained_models\client_001_kd_model.pth `
  --cloud_url http://127.0.0.1:8000 `
  --threshold 0.9 `
  --batch_size 32 `
  --cloud_flush_size 32 `
  --max_pending_cloud 4 `
  --num_batches 0 `
  --save_path D:\轻量化\real_deploy_results_radar_full_t090_async32
```

```powershell
python edge_cloud_complete_experiment\real_deploy\edge_client.py `
  --dataset_type radar `
  --num_classes 7 `
  --data_path D:\轻量化\数据集\Radar Emitter Individual Identification\dataGen\RadarDataset_20251124_144839_161000samples_Repeat1.mat `
  --edge_model_path D:\轻量化\project\result\complex_complex_resnet50_radar_20251124_180624\kd_trained_models\client_001_kd_model.pth `
  --cloud_url http://127.0.0.1:8000 `
  --threshold 0.95 `
  --batch_size 32 `
  --cloud_flush_size 32 `
  --max_pending_cloud 4 `
  --num_batches 0 `
  --save_path D:\轻量化\real_deploy_results_radar_full_t095_async32
```
