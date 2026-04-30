#!/usr/bin/env python3
from pathlib import Path


ROOT = Path(r"D:\轻量化")
EDGE = r"python edge_cloud_complete_experiment\real_deploy\edge_client.py"


LINK11 = {
    "dataset_type": "link11",
    "num_classes": 7,
    "data_path": r"D:\轻量化\数据集\link11_route_two_receivers_data.pkl",
    "edge_model_path": r"D:\轻量化\project\result\complex_complex_resnet50_link11_20251213_131132\kd_trained_models\client_001_kd_model.pth",
}

RML2016 = {
    "dataset_type": "rml2016",
    "num_classes": 6,
    "data_path": r"D:\轻量化\数据集\rml2016_style_fixed_SNR6-18dB.pkl",
    "edge_model_path": r"D:\轻量化\project\result\complex_complex_resnet50_rml2016_20251212_105404\kd_trained_models\client_001_kd_model.pth",
}

RADAR = {
    "dataset_type": "radar",
    "num_classes": 7,
    "data_path": r"D:\轻量化\数据集\Radar Emitter Individual Identification\dataGen\RadarDataset_20251124_144839_161000samples_Repeat1.mat",
    "edge_model_path": r"D:\轻量化\project\result\complex_complex_resnet50_radar_20251124_180624\kd_trained_models\client_001_kd_model.pth",
}


def ps_command(cfg, threshold, save_name, extra=None):
    extra = extra or []
    lines = [
        EDGE + " `",
        f"  --dataset_type {cfg['dataset_type']} `",
        f"  --num_classes {cfg['num_classes']} `",
        f"  --data_path {cfg['data_path']} `",
        f"  --edge_model_path {cfg['edge_model_path']} `",
        "  --cloud_url http://127.0.0.1:8000 `",
        f"  --threshold {threshold:.3g} `",
        "  --batch_size 32 `",
        "  --cloud_flush_size 32 `",
        "  --max_pending_cloud 4 `",
        "  --num_batches 0 `",
        f"  --save_path D:\\轻量化\\{save_name}",
    ]
    if extra:
        lines[-1] += " `"
        for idx, item in enumerate(extra):
            suffix = " `" if idx < len(extra) - 1 else ""
            lines.append(f"  {item}{suffix}")
    return "\n".join(lines)


def main():
    out = []
    out.append("# IoT-J Experiment Commands\n")
    out.append("Run these commands in PowerShell from `D:\\轻量化`.\n")

    out.append("## Link11 Additional Thresholds\n")
    for t in [0.70, 0.85, 0.975]:
        out.append("```powershell")
        out.append(ps_command(LINK11, t, f"real_deploy_results_link11_full_t{int(t*1000):03d}_async32"))
        out.append("```\n")

    out.append("## Link11 Noise Robustness\n")
    for snr in [20, 15, 10, 5]:
        out.append("```powershell")
        out.append(
            ps_command(
                LINK11,
                0.95,
                f"real_deploy_results_link11_full_t095_noise{snr}db_async32",
                [r"--add_noise `", "--noise_type awgn `", f"--noise_snr_db {snr}"],
            ).replace("` `", "`")
        )
        out.append("```\n")

    out.append("## Link11 Flush Size Sensitivity\n")
    for flush in [8, 16, 64]:
        cmd = ps_command(LINK11, 0.95, f"real_deploy_results_link11_full_t095_async{flush}")
        cmd = cmd.replace("--cloud_flush_size 32", f"--cloud_flush_size {flush}")
        out.append("```powershell")
        out.append(cmd)
        out.append("```\n")

    out.append("## Link11 Pending Request Sensitivity\n")
    for pending in [1, 2, 8]:
        cmd = ps_command(LINK11, 0.95, f"real_deploy_results_link11_full_t095_async32_p{pending}")
        cmd = cmd.replace("--max_pending_cloud 4", f"--max_pending_cloud {pending}")
        out.append("```powershell")
        out.append(cmd)
        out.append("```\n")

    out.append("## Link11 Sync Ablation at Threshold 0.95\n")
    out.append("```powershell")
    out.append(
        ps_command(
            LINK11,
            0.95,
            "real_deploy_results_link11_full_t095_sync32",
            ["--sync_cloud"],
        )
    )
    out.append("```\n")

    out.append("## RML2016 SNR Split Experiments\n")
    for lo, hi in [(6, 10), (10, 14), (14, 18)]:
        out.append("```powershell")
        out.append(
            ps_command(
                RML2016,
                0.95,
                f"real_deploy_results_rml2016_snr{lo}_{hi}_t095_async32",
                [f"--radioml_snr_min {lo} `", f"--radioml_snr_max {hi}"],
            ).replace("` `", "`")
        )
        out.append("```\n")

    out.append("## Radar Minimum Matrix, Run Only After Radar .mat Exists\n")
    for t in [1.01, 0.80, 0.90, 0.95]:
        out.append("```powershell")
        out.append(ps_command(RADAR, t, f"real_deploy_results_radar_full_t{int(t*100):03d}_async32"))
        out.append("```\n")

    target = ROOT / "edge_cloud_complete_experiment" / "paper_draft" / "iotj_experiment_commands.md"
    target.write_text("\n".join(out), encoding="utf-8")
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
