import traceback

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

_NODE_SPECS = [
    (".nodes.extract", "ExtractSkeletonFromPose", "Extract Skeleton From Pose"),
    (".nodes.transform", "ComputeRetargetTransform", "Compute Retarget Transform"),
    (".nodes.transform", "ApplyRetargetTransform", "Apply Retarget Transform"),
    (".nodes.visualization", "SkeletonToOpenPoseImage", "Skeleton To OpenPose Image"),
    (".nodes.face_landmarker", "MediaPipeFaceLandmarker", "MediaPipe Face Landmarker"),
    (".nodes.reorient_face_mesh", "ReorientFaceMesh", "Reorient Face Mesh"),
    (".nodes.render_textured_face", "RenderTexturedFaceMesh", "Render Textured Face Mesh"),
]

for module_path, class_name, display_name in _NODE_SPECS:
    try:
        module = __import__(__name__ + module_path, fromlist=[class_name])
        NODE_CLASS_MAPPINGS[class_name] = getattr(module, class_name)
        NODE_DISPLAY_NAME_MAPPINGS[class_name] = display_name
    except Exception:
        print(f"[Skeletonretarget] Failed to register {class_name} from {module_path}:")
        traceback.print_exc()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
