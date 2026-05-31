
import unittest
import torch
import sys
import os
import math

# Add parent directory to path to import modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nodes.transform import ComputeRetargetTransform, ApplyRetargetTransform
from utils.definitions import LIMB_CONNECTIONS

class TestRetargeting(unittest.TestCase):
    def setUp(self):
        # Mock class for ComfyUI nodes (since they use @classmethod for INPUT_TYPES but instance methods for execution)
        self.compute_node = ComputeRetargetTransform()
        self.apply_node = ApplyRetargetTransform()

    def test_face_connections_exist(self):
        """Verify inner mouth connections are present in COCO-133 definitions."""
        face_conns = LIMB_CONNECTIONS["COCO-133"]["face"]
        
        # Inner mouth indices are 60-67 (relative to face start 23 -> 83-90 in global? No, definitions use relative generation then offset?)
        # Let's check definitions.py logic.
        # _generate_face_connections(start_idx)
        # face start is 23.
        # Inner mouth 60-67 relative to start.
        # So exact indices should be 23+60=83 to 23+67=90.
        
        # Check if connections involving these indices exist
        found_inner_mouth = False
        for p1, p2 in face_conns:
            if (p1 >= 83 and p1 <= 90) or (p2 >= 83 and p2 <= 90):
                found_inner_mouth = True
                break
        
        self.assertTrue(found_inner_mouth, "Inner mouth connections (indices 83-90) not found in text definitions.")

    def test_relative_retargeting_logic(self):
        """Verify relative retargeting math."""
        # Setup Tensors
        # Single point for simplicity: index 0
        # Format COCO-18 (18 points)
        
        # Driving Skeletons
        # Initial: (0, 0)
        # Current: (10, 10) -> Motion is (+10, +10)
        driving_initial = torch.zeros((18, 3))
        driving_initial[:, 2] = 1.0 # Conf
        
        driving_current = torch.zeros((1, 18, 3)) # Seq of 1 frame
        driving_current[0, :, 0] = 0.5 # x moves +0.5
        driving_current[0, :, 1] = 0.5 # y moves +0.5
        driving_current[0, :, 2] = 1.0
        
        # Reference Skeleton
        # Initial: (100, 100) (Profile view far away)
        reference = torch.zeros((18, 3))
        reference[:, 0] = 100.0
        reference[:, 1] = 100.0
        reference[:, 2] = 1.0
        
        # 1. Compute Transform
        # hips anchor (indices 8, 11 for COCO-18)
        # We need valid hips for anchor computation
        driving_initial[8, :2] = torch.tensor([0.0, 0.0])
        driving_initial[11, :2] = torch.tensor([0.0, 0.0])
        
        reference[8, :2] = torch.tensor([100.0, 100.0])
        reference[11, :2] = torch.tensor([100.0, 100.0])
        
        transform, _ = self.compute_node.compute(
            reference_skeleton=reference,
            driving_skeleton=driving_initial,
            format="COCO-18",
            anchor_mode="hips",
            enable_scale=False, # Disable scale to test pure relative motion
            enable_rotation=False
        )
        
        # Verify initial poses are stored
        self.assertIn("driving_initial_pose", transform)
        self.assertIn("reference_initial_pose", transform)
        
        # 2. Apply Relative
        result_relative, _ = self.apply_node.apply(
            skeleton_sequence=driving_current,
            transform=transform,
            bounds_mode="none",
            retargeting_mode="relative",
            min_confidence=0.0
        )
        
        # Expected: Reference Initial (100, 100) + Delta (0.5, 0.5) = (100.5, 100.5)
        # Note: Delta = driving_current (0.5) - driving_initial (0.0)
        
        res_x = result_relative[0, 0, 0].item()
        res_y = result_relative[0, 0, 1].item()
        
        print(f"Relative Result: ({res_x}, {res_y})")
        
        self.assertAlmostEqual(res_x, 100.5, places=4)
        self.assertAlmostEqual(res_y, 100.5, places=4)
        
    def test_absolute_retargeting_logic(self):
        """Verify absolute retargeting (legacy) works as expected."""
         # Driving: Initial (0,0), Current (0.5, 0.5)
        driving_initial = torch.zeros((18, 3))
        driving_initial[:, 2] = 1.0
        
        driving_current = torch.zeros((1, 18, 3))
        driving_current[0, :, 0] = 0.5
        driving_current[0, :, 1] = 0.5
        driving_current[0, :, 2] = 1.0
        
        # Reference: (100, 100)
        reference = torch.zeros((18, 3))
        reference[:, 0] = 100.0
        reference[:, 1] = 100.0
        reference[:, 2] = 1.0
        
        # Anchors (hips 8, 11)
        driving_initial[8:12, :2] = 0.0 # Anchor at 0,0
        reference[8:12, :2] = 100.0 # Anchor at 100,100
        
        transform, _ = self.compute_node.compute(
            reference, driving_initial, "COCO-18", "hips", False, False
        )
        
        # Apply Absolute
        result_absolute, _ = self.apply_node.apply(
            driving_current, transform, "none", "absolute", 0.0
        )
        
        # Absolute Logic: 
        # 1. Translate driving current to driving anchor origin: (0.5, 0.5) - (0,0) = (0.5, 0.5)
        # 2. Add reference anchor: (0.5, 0.5) + (100, 100) = (100.5, 100.5)
        
        # Wait, if driving anchor is computed from DRIVING SKELETON (initial), then:
        # driving_anchor = (0,0)
        # sequence point = (0.5, 0.5)
        # centered = (0.5, 0.5)
        # ref anchor = (100, 100)
        # result = (100.5, 100.5)
        
        # It seems simple translation yields same result for simple translation case.
        # Let's differentiate them.
        
        # Case where they differ: Scale or Rotation?
        # Or if Reference Initial Pose != Reference Anchor?
        # If Reference is standing at X=100, but we want to map it to Driving X=0.
        # Absolute maps Driving 0.5 -> Ref 100.5 (centering match).
        
        # Relative maps Motion (+0.5) -> Ref (+0.5).
        
        # They produce the same result for pure translation if scales match.
        
        res_x = result_absolute[0, 0, 0].item()
        res_y = result_absolute[0, 0, 1].item()
        
        self.assertAlmostEqual(res_x, 100.5, places=4)

    def _build_arm_skeleton(self, neck, shoulder, elbow, wrist, hips):
        """Helper: build a minimal COCO-18 skeleton with given right-arm positions.

        Positions are 2-tuples; hips is a single (x, y) shared by both hips so that
        the hip anchor lands on a known point.
        """
        s = torch.zeros((18, 3))
        s[:, 2] = 1.0
        s[1, :2] = torch.tensor(neck)
        s[2, :2] = torch.tensor(shoulder)
        s[3, :2] = torch.tensor(elbow)
        s[4, :2] = torch.tensor(wrist)
        s[8, :2] = torch.tensor(hips)
        s[11, :2] = torch.tensor(hips)
        return s

    def test_fk_preserves_reference_bone_lengths(self):
        """FK mode: output bones should always equal reference bone lengths."""
        # Driving has 1-unit upper arm and 1-unit forearm.
        driving_initial = self._build_arm_skeleton(
            neck=(5.0, 5.0), shoulder=(6.0, 5.0),
            elbow=(7.0, 5.0), wrist=(8.0, 5.0), hips=(5.0, 8.0),
        )
        # Driving current: forearm rotated 90 degrees up (toward -y).
        driving_current = driving_initial.unsqueeze(0).clone()
        driving_current[0, 3, :2] = torch.tensor([7.0, 5.0])  # elbow unchanged
        driving_current[0, 4, :2] = torch.tensor([7.0, 4.0])  # wrist now above elbow

        # Reference has 2-unit upper arm and 2-unit forearm (different proportions).
        reference = self._build_arm_skeleton(
            neck=(10.0, 10.0), shoulder=(12.0, 10.0),
            elbow=(14.0, 10.0), wrist=(16.0, 10.0), hips=(10.0, 16.0),
        )

        transform, _ = self.compute_node.compute(
            reference, driving_initial, "COCO-18", "hips",
            enable_scale=False, enable_rotation=False,
        )

        result, _ = self.apply_node.apply(
            driving_current, transform, "none", "fk", 0.0
        )

        shoulder_out = result[0, 2, :2]
        elbow_out = result[0, 3, :2]
        wrist_out = result[0, 4, :2]

        upper_len = torch.norm(elbow_out - shoulder_out).item()
        forearm_len = torch.norm(wrist_out - elbow_out).item()

        # Reference bone lengths are both 2.0; FK must preserve them exactly.
        self.assertAlmostEqual(upper_len, 2.0, places=4)
        self.assertAlmostEqual(forearm_len, 2.0, places=4)
        # Wrist should be above elbow (smaller y) since forearm rotated up.
        self.assertLess(wrist_out[1].item(), elbow_out[1].item())

    def test_per_bone_rescale_arm_longer(self):
        """Relative mode with per-bone rescale: driving>reference should not over-extend.

        Without rescale, when L_driving > L_reference and the arm rotates, the output
        arm becomes longer than the reference arm. With rescale, the rescaled delta
        cancels that overshoot for a single bone rotated in isolation.
        """
        # Driving has 2-unit upper arm, reference has 1-unit upper arm.
        # Shoulder stationary; elbow rotates 90 degrees up.
        driving_initial = self._build_arm_skeleton(
            neck=(5.0, 5.0), shoulder=(5.0, 5.0),
            elbow=(7.0, 5.0), wrist=(7.0, 5.0), hips=(5.0, 8.0),
        )
        driving_current = driving_initial.unsqueeze(0).clone()
        driving_current[0, 3, :2] = torch.tensor([5.0, 3.0])  # elbow up by 2 (90 deg)
        # Wrist coincides with elbow; ignore wrist for this test.
        driving_current[0, 4, :2] = torch.tensor([5.0, 3.0])

        reference = self._build_arm_skeleton(
            neck=(10.0, 10.0), shoulder=(10.0, 10.0),
            elbow=(11.0, 10.0), wrist=(11.0, 10.0), hips=(10.0, 14.0),
        )

        transform, _ = self.compute_node.compute(
            reference, driving_initial, "COCO-18", "hips",
            enable_scale=False, enable_rotation=False,
        )

        result_rel, _ = self.apply_node.apply(
            driving_current, transform, "none", "relative", 0.0
        )

        shoulder_out = result_rel[0, 2, :2]
        elbow_out = result_rel[0, 3, :2]
        upper_len = torch.norm(elbow_out - shoulder_out).item()

        # Per-bone rescale: delta = (5,3)-(7,5) = (-2,-2); ratio = 1/2; scaled delta = (-1,-1).
        # output = (11,10) + (-1,-1) = (10, 9). |(10,9)-(10,10)| = 1.0 = reference bone length.
        self.assertAlmostEqual(upper_len, 1.0, places=4)

    def test_fk_preserves_reference_hip_width(self):
        """FK must preserve reference t-pose joint angles when driving angles don't change.

        Mirrors the real-world bug: driving and reference have different hip-to-neck
        angles (driving narrow, reference wide). When driving's hips don't rotate
        between frames, the output hips should stay at the reference t-pose
        positions -- preserving the reference's wider hip splay.
        """
        # COCO-18, 18 keypoints. Build a torso with driving=narrow, reference=wide.
        driving_initial = torch.zeros((18, 3))
        driving_initial[:, 2] = 1.0
        # Driving: neck=(517,278); hips nearly under neck.
        driving_initial[1, :2] = torch.tensor([517.0, 278.0])
        driving_initial[8, :2] = torch.tensor([487.0, 507.0])   # right_hip
        driving_initial[11, :2] = torch.tensor([572.0, 505.0])  # left_hip
        # Shoulders so anchor computation doesn't crash.
        driving_initial[2, :2] = torch.tensor([423.0, 274.0])
        driving_initial[5, :2] = torch.tensor([625.0, 274.0])

        # Driving current = same hips (no hip rotation between frames).
        driving_current = driving_initial.unsqueeze(0).clone()

        # Reference: wider hip splay.
        reference = torch.zeros((18, 3))
        reference[:, 2] = 1.0
        reference[1, :2] = torch.tensor([532.0, 465.0])
        reference[8, :2] = torch.tensor([435.0, 760.0])   # right_hip wider
        reference[11, :2] = torch.tensor([638.0, 770.0])  # left_hip wider
        reference[2, :2] = torch.tensor([353.0, 463.0])
        reference[5, :2] = torch.tensor([720.0, 467.0])

        transform, _ = self.compute_node.compute(
            reference, driving_initial, "COCO-18", "hips",
            enable_scale=False, enable_rotation=False,
        )

        result, _ = self.apply_node.apply(
            driving_current, transform, "none", "fk", 0.0
        )

        out_right_hip = result[0, 8, :2]
        out_left_hip = result[0, 11, :2]
        out_hip_width = (out_left_hip[0] - out_right_hip[0]).item()
        ref_hip_width = 638.0 - 435.0  # = 203

        self.assertAlmostEqual(out_hip_width, ref_hip_width, places=2)

    def test_fk_preserves_foreshortening(self):
        """FK mode must preserve per-frame foreshortening as a ratio.

        If the driving arm halves in the image plane (perspective), the output arm
        should halve relative to the reference bone length -- not snap back to it.
        """
        # Driving initial: upper-arm = 2 along +x.
        driving_initial = self._build_arm_skeleton(
            neck=(5.0, 5.0), shoulder=(5.0, 5.0),
            elbow=(7.0, 5.0), wrist=(7.0, 5.0), hips=(5.0, 8.0),
        )
        # Driving current: upper-arm foreshortened to 1.0 (50% of original) along +x.
        driving_current = driving_initial.unsqueeze(0).clone()
        driving_current[0, 3, :2] = torch.tensor([6.0, 5.0])
        driving_current[0, 4, :2] = torch.tensor([6.0, 5.0])

        # Reference: upper-arm = 4 along +x.
        reference = self._build_arm_skeleton(
            neck=(10.0, 10.0), shoulder=(10.0, 10.0),
            elbow=(14.0, 10.0), wrist=(14.0, 10.0), hips=(10.0, 14.0),
        )

        transform, _ = self.compute_node.compute(
            reference, driving_initial, "COCO-18", "hips",
            enable_scale=False, enable_rotation=False,
        )

        result, _ = self.apply_node.apply(
            driving_current, transform, "none", "fk", 0.0
        )

        shoulder_out = result[0, 2, :2]
        elbow_out = result[0, 3, :2]
        upper_len = torch.norm(elbow_out - shoulder_out).item()

        # Driving foreshortened to 50%; reference bone = 4; expected output = 2.
        self.assertAlmostEqual(upper_len, 2.0, places=4)

if __name__ == '__main__':
    unittest.main()
