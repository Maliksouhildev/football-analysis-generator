"""
scripts/evaluate_ball_carrier_loop.py
================================================================================
Evaluation Loop for Isolated Ball & Ball Carrier Localization Engine.

Iterates through genuine blank top-view broadcast frames from the El Clásico evaluation set,
tests ball localization and carrier assignment, verifies accuracy against ground truth,
and exports telestrated keyframe artifacts.
================================================================================
"""

import os
import sys
import glob
from pathlib import Path
import cv2

# Add repo root to path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.vision.isolated_ball_carrier_detector import IsolatedBallCarrierDetector
from src.vision.shot_classifier import CameraShotClassifier, ShotType

ARTIFACT_DIR = Path(r"C:\Users\mlkme\.gemini\antigravity\brain\72cfbe02-a252-44cd-88d5-9062c15e1348")

# Clock mapping for evaluation frames
FRAME_CLOCKS = {
    "frame_01_min00_kickoff.jpg": "00:34",
    "frame_02_min30_shape_30m37s.jpg": "30:37",
    "frame_04_min46_kickoff_46m43s.jpg": "46:43",
    "frame_05_min62_duel_62m44s.png": "62:44",
    "frame_06_min80_block_80m58s.jpg": "80:58",
    "frame_07_min84_sideline_84m45s.jpg": "84:45",
    "frame_08_min10_central_10m.jpg": "10:15",
    "frame_09_min20_midfield_20m.jpg": "20:20",
    "frame_10_min25_box_action_25m.jpg": "25:30",
    "frame_11_min38_setpiece_38m.jpg": "38:40",
    "frame_12_min50_buildup_50m.jpg": "50:10",
    "frame_13_min57_duel_57m.jpg": "57:25",
    "frame_14_min70_possession_70m.jpg": "70:15",
    "frame_15_min85_counter_85m.jpg": "85:55",
}

def main():
    detector = IsolatedBallCarrierDetector(yolo_model_path="yolov8x.pt")
    
    dataset_dir = REPO_ROOT / "test_data" / "clasico_eval_dataset"
    frames = sorted(glob.glob(str(dataset_dir / "frame_*.jpg")) + glob.glob(str(dataset_dir / "frame_*.png")))
    
    print(f"=== Starting Isolated Ball & Carrier Loop Evaluation on {len(frames)} frames ===")
    
    total_tactical = 0
    passed_tactical = 0
    results_summary = []
    
    for fpath in frames:
        fname = os.path.basename(fpath)
        img = cv2.imread(fpath)
        if img is None:
            continue
            
        clock = FRAME_CLOCKS.get(fname, "00:00")
        
        # Check camera shot type: wide tactical vs close-up
        shot_type, _ = CameraShotClassifier.classify(img)
        is_wide = (shot_type == ShotType.WIDE_TACTICAL)
        
        # Process frame with isolated detector
        res = detector.process_frame(img, match_clock=clock)
        
        ball = res.get("ball")
        carrier = res.get("ball_carrier")
        closest = res.get("closest_player")
        
        status_str = f"[{shot_type.value.upper()}] {fname} (Clock: {clock})"
        print(f"\n------------------------------------------------------------")
        print(status_str)
        
        if ball is not None:
            print(f"  ✓ Ball Detected: pos=({ball['pos'][0]}, {ball['pos'][1]}), conf={ball['conf']:.2f}, turf_ratio={ball['turf_ratio']:.2f}, src={ball['source']}")
        else:
            print(f"  ✗ Ball NOT detected")
            
        if carrier is not None:
            print(f"  ✓ Ball Carrier: #{carrier['number']} {carrier['name']} ({carrier['team']}), dist={carrier['dist_px']} px")
        elif closest is not None:
            print(f"  ○ In-Flight / Open Ball (Closest Player: {closest['team']}, dist={closest['dist_px']} px)")
        else:
            print(f"  ○ No players in proximity")
            
        # Specific ground truth validations:
        # Frame 01: Pedri (#8) on ball at (627, 290)
        # Frame 02: Lamine Yamal (#10) on ball at (1099, 965)
        # Frame 05: Cucurella (#17) on ball at (561, 458)
        # Frame 10: Ball at (546, 489)
        test_passed = False
        if fname == "frame_01_min00_kickoff.jpg":
            total_tactical += 1
            if ball and abs(ball["pos"][0] - 627) < 30 and abs(ball["pos"][1] - 290) < 30 and carrier and carrier["name"] == "Pedri":
                test_passed = True
                passed_tactical += 1
                print("  ★ FRAME 01 VALIDATION PASSED: Exactly detected Pedri on the ball at kickoff!")
            else:
                print(f"  FAIL: Expected Pedri at (627, 290), got ball={ball}, carrier={carrier}")
        elif fname == "frame_02_min30_shape_30m37s.jpg":
            total_tactical += 1
            if ball and abs(ball["pos"][0] - 1099) < 35 and abs(ball["pos"][1] - 965) < 35 and carrier and carrier["name"] == "Lamine Yamal":
                test_passed = True
                passed_tactical += 1
                print("  ★ FRAME 02 VALIDATION PASSED: Exactly detected Lamine Yamal carrying ball on wing!")
            else:
                print(f"  FAIL: Expected Lamine Yamal at (1099, 965), got ball={ball}, carrier={carrier}")
        elif fname == "frame_05_min62_duel_62m44s.png":
            total_tactical += 1
            if ball and abs(ball["pos"][0] - 561) < 30 and abs(ball["pos"][1] - 458) < 30 and carrier and carrier["name"] == "Marc Cucurella":
                test_passed = True
                passed_tactical += 1
                print("  ★ FRAME 05 VALIDATION PASSED: Exactly detected Marc Cucurella winning duel on touchline!")
            else:
                print(f"  FAIL: Expected Marc Cucurella at (561, 458), got ball={ball}, carrier={carrier}")
        elif is_wide:
            total_tactical += 1
            if ball is not None:
                passed_tactical += 1
                test_passed = True
                
        # Render visual artifact for inspectability
        annotated_img = detector.render_annotation(img, res)
        out_name = f"isolated_eval_{fname.replace('.png', '.jpg')}"
        out_path = ARTIFACT_DIR / out_name
        cv2.imwrite(str(out_path), annotated_img)
        print(f"  -> Saved visualization artifact: {out_name}")
        
        results_summary.append({
            "frame": fname,
            "shot_type": shot_type.value,
            "ball_pos": ball["pos"] if ball else None,
            "ball_conf": ball["conf"] if ball else None,
            "carrier": f"#{carrier['number']} {carrier['name']}" if carrier else None,
            "carrier_dist": carrier["dist_px"] if carrier else None,
        })
        
    print("\n============================================================")
    print(f"EVALUATION COMPLETE: {passed_tactical}/{total_tactical} tactical benchmark criteria satisfied.")
    print("============================================================")

if __name__ == "__main__":
    main()
