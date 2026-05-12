param(
  [string]$CloudUrl = "http://127.0.0.1:8000",
  [switch]$Force,
  [switch]$Quick,
  [switch]$SkipHealthCheck
)

$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $root

function Test-CloudServer {
  if ($SkipHealthCheck) {
    Write-Host "[WARN] Skipping cloud health check."
    return
  }

  $healthUrl = $CloudUrl.TrimEnd("/") + "/health"
  $health = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 5
  Write-Host "Cloud health OK: dataset=$($health.dataset_type), model=$($health.cloud_model_name), device=$($health.device)"

  if ($health.dataset_type -ne "radioml" -or $health.cloud_model_name -ne "complex_cnn1d_radioml") {
    throw "Cloud server mismatch. Expected dataset=radioml and model=complex_cnn1d_radioml."
  }
}

function Invoke-EdgeRun {
  param(
    [Parameter(Mandatory = $true)]
    [string]$Name,
    [Parameter(Mandatory = $true)]
    [string[]]$Args
  )

  $savePath = Join-Path $root $Name
  $jsonPath = Join-Path $savePath "real_deploy_results.json"
  if ((Test-Path $jsonPath) -and (-not $Force)) {
    Write-Host "[SKIP] $Name already exists. Use -Force to rerun."
    return
  }

  Write-Host ""
  Write-Host "=== Running $Name ==="
  python @Args "--save_path" $savePath
  if ($LASTEXITCODE -ne 0) {
    throw "$Name failed with exit code $LASTEXITCODE"
  }
}

Test-CloudServer

$common = @(
  "real_deploy/edge_client.py",
  "--dataset_type", "radioml",
  "--num_classes", "11",
  "--edge_model_name", "real_cnn1d_radioml",
  "--data_path", "data/radioml/RML2016.10a_dict_optimized.pkl",
  "--edge_model_path", "weights/radioml_edge/kd_trained_models/client_001_kd_model.pth",
  "--cloud_url", $CloudUrl,
  "--batch_size", "32",
  "--max_pending_cloud", "4",
  "--radioml_snr_min", "10",
  "--radioml_snr_max", "18",
  "--normalize_iq",
  "--num_batches", "0"
)

Invoke-EdgeRun "real_deploy_results_radioml_edgeonly" ($common + @("--threshold", "0.00", "--cloud_flush_size", "32"))
Invoke-EdgeRun "real_deploy_results_radioml_allcloud" ($common + @("--threshold", "1.01", "--cloud_flush_size", "32"))
Invoke-EdgeRun "real_deploy_results_radioml_t095_async32" ($common + @("--threshold", "0.95", "--cloud_flush_size", "32"))
Invoke-EdgeRun "real_deploy_results_radioml_adaptive_cr015" ($common + @("--threshold", "0.90", "--adaptive_threshold", "--target_cloud_ratio", "0.15", "--cloud_flush_size", "32"))

if (-not $Quick) {
  Invoke-EdgeRun "real_deploy_results_radioml_adaptive_cr005" ($common + @("--threshold", "0.90", "--adaptive_threshold", "--target_cloud_ratio", "0.05", "--cloud_flush_size", "32"))
  Invoke-EdgeRun "real_deploy_results_radioml_adaptive_cr010" ($common + @("--threshold", "0.90", "--adaptive_threshold", "--target_cloud_ratio", "0.10", "--cloud_flush_size", "32"))
  Invoke-EdgeRun "real_deploy_results_radioml_adaptive_cr020" ($common + @("--threshold", "0.90", "--adaptive_threshold", "--target_cloud_ratio", "0.20", "--cloud_flush_size", "32"))
  Invoke-EdgeRun "real_deploy_results_radioml_random015" ($common + @("--threshold", "0.90", "--cloud_flush_size", "32", "--offload_policy", "random_ratio", "--offload_ratio", "0.15"))
  Invoke-EdgeRun "real_deploy_results_radioml_lowconf015" ($common + @("--threshold", "0.90", "--cloud_flush_size", "32", "--offload_policy", "low_confidence_ratio", "--offload_ratio", "0.15"))
}

python scripts/summarize_real_deploy_results.py --root . --output results/real_deploy_summary.csv
