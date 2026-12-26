from __future__ import annotations

import sys
import tempfile
from pathlib import Path


ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)

if str(ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT),
    )


from execution.shot_executor import (
    ShotExecutor,
)
from planner.config import COMFYUI_DIRECTORY

from pipeline.h3_scene_continuity import (
    H3SceneContinuity,
)

from pipeline.identity_anchor_store import (
    IdentityAnchorStore,
)
from pipeline.reference_manager import (
    ReferenceManager,
)


class FakeClient:

    @staticmethod
    def convert_workflow(
        workflow,
    ):
        return workflow


def check_user_uploads() -> None:
    from pipeline.reference_manager import apply_user_references

    plan = {
        "characters": [{"character_id": "char_001", "name": "Mara", "reference_mode": "story_generated"}],
        "scenes": [{"scene_id": "scene_001", "location": "Depot"}],
        "shots": [{
            "shot_id": "s1", "scene_id": "scene_001", "character_ids": ["char_001"],
            "reference_images": ["/p/board.png"],
            "reference_roles": [{"path": "/p/board.png", "role": "storyboard"}],
            "dialogue_events": [{"speaker_name": "Mara"}],
        }],
    }
    plan["user_references"] = {
        "characters": {"char_001": {"voice": "/p/user_refs/v.wav"}},
        "locations": {"depot": {"image": "/p/user_refs/bg.png"}},
    }
    apply_user_references(plan)
    shot, character = plan["shots"][0], plan["characters"][0]
    assert shot["reference_images"] == ["/p/user_refs/bg.png", "/p/board.png"]
    assert shot["reference_audio_paths"] == ["/p/user_refs/v.wav"]
    assert character["reference_mode"] == "story_generated", "A voice sample must keep the face anchor."

    plan["user_references"] = {"characters": {"char_001": {"images": ["/p/user_refs/face.png"]}}}
    apply_user_references(plan)
    assert shot["reference_images"] == ["/p/user_refs/face.png", "/p/board.png"]
    assert shot["reference_audio_paths"] == [] and character["reference_mode"] == "provided"

    plan["user_references"] = {}
    apply_user_references(plan)
    assert shot["reference_images"] == ["/p/board.png"]
    assert character["reference_paths"] == [] and character["reference_mode"] == "story_generated"


def check_music_per_act() -> None:
    from pipeline.reference_manager import music_for_shot

    plan = {
        "scenes": [{"scene_id": f"scene_{n:03d}", "scene_number": n} for n in range(1, 13)],
        "user_references": {"music": {"tracks": {"all": "a.wav", "act2": "b.wav"}}},
    }
    heard = [music_for_shot(plan, {"scene_id": f"scene_{n:03d}"}) for n in (1, 4, 5, 8, 9, 12)]
    assert heard == ["a.wav", "a.wav", "b.wav", "b.wav", "a.wav", "a.wav"], heard
    plan["user_references"] = {"music": {"path": "old.wav"}}
    assert music_for_shot(plan, {"scene_id": "scene_007"}) == "old.wav"
    assert music_for_shot({}, {"scene_id": "scene_001"}) == ""


def main() -> None:
    check_user_uploads()
    check_music_per_act()

    with tempfile.TemporaryDirectory(
        prefix="h3_reference_test_"
    ) as raw_root:

        root = Path(
            raw_root
        ).resolve()

        comfy_input = (
            root
            / COMFYUI_DIRECTORY
            / "input"
        )

        source_dir = (
            root
            / "source"
        )

        source_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        source = (
            source_dir
            / "reference.png"
        )

        source.write_bytes(
            b"fake-png-data"
        )

        # ----------------------------------------------------
        # REFERENCE FILE PATH CONTRACT
        # ----------------------------------------------------

        executor = ShotExecutor(
            comfy_client=FakeClient(),
            project_root=root,
            comfy_input_dir=(
                comfy_input
                / "production_test"
                / "gpu_0"
                / "scene_001"
            ),
        )

        returned = (
            executor.copy_input(
                source,
                "shot_001_image_1",
            )
        )

        expected = (
            "production_test/"
            "gpu_0/"
            "scene_001/"
            "shot_001_image_1_reference.png"
        )

        if returned != expected:

            raise RuntimeError(
                "Reference path contract failed.\n"
                f"Expected: {expected!r}\n"
                f"Received: {returned!r}"
            )

        copied = (
            comfy_input
            / returned
        )

        if not copied.is_file():

            raise RuntimeError(
                "Reference file was not copied "
                "to the expected ComfyUI input path.\n"
                f"Expected file: {copied}"
            )

        if copied.stat().st_size <= 0:

            raise RuntimeError(
                "Copied reference file is empty.\n"
                f"File: {copied}"
            )

        # ----------------------------------------------------
        # WORKFLOW LOADER PATH CONTRACT
        # ----------------------------------------------------

        workflow = {
            "nodes": [],
            "links": [],
            "last_node_id": 0,
            "last_link_id": 0,
        }

        node_id, output_slot = (
            executor.builder._add_load_image(
                workflow,
                returned,
            )
        )

        if node_id != 1:

            raise RuntimeError(
                "Unexpected LoadImage node ID.\n"
                f"Expected: 1\n"
                f"Received: {node_id}"
            )

        if output_slot != 0:

            raise RuntimeError(
                "Unexpected LoadImage output slot.\n"
                f"Expected: 0\n"
                f"Received: {output_slot}"
            )

        nodes = workflow.get(
            "nodes",
            [],
        )

        if len(nodes) != 1:

            raise RuntimeError(
                "Expected exactly one LoadImage node "
                "in the test workflow."
            )

        node = nodes[0]

        widgets = node.get(
            "widgets_values",
            [],
        )

        if not widgets:

            raise RuntimeError(
                "LoadImage node has no widgets_values."
            )

        workflow_path = (
            widgets[0]
        )

        if workflow_path != expected:

            raise RuntimeError(
                "Workflow LoadImage path does not "
                "match the copied ComfyUI-relative path.\n"
                f"Expected: {expected!r}\n"
                f"Received: {workflow_path!r}"
            )

        # ----------------------------------------------------
        # PRODUCTION ISOLATION CONTRACT
        # ----------------------------------------------------

        continuity_a = H3SceneContinuity(
            root,
            production_id="production_a",
        )

        continuity_b = H3SceneContinuity(
            root,
            production_id="production_b",
        )

        identity_a = IdentityAnchorStore(
            root,
            production_id="production_a",
        )

        identity_b = IdentityAnchorStore(
            root,
            production_id="production_b",
        )

        if (
            continuity_a.root
            == continuity_b.root
        ):

            raise RuntimeError(
                "Continuity storage is not "
                "production-isolated."
            )

        if (
            identity_a.root
            == identity_b.root
        ):

            raise RuntimeError(
                "Identity anchor storage is not "
                "production-isolated."
            )

        if (
            "production_a"
            not in str(
                continuity_a.root
            )
        ):

            raise RuntimeError(
                "Production A continuity path does not "
                "contain production_a."
            )

        if (
            "production_b"
            not in str(
                continuity_b.root
            )
        ):

            raise RuntimeError(
                "Production B continuity path does not "
                "contain production_b."
            )

        if (
            "production_a"
            not in str(
                identity_a.root
            )
        ):

            raise RuntimeError(
                "Production A identity path does not "
                "contain production_a."
            )

        if (
            "production_b"
            not in str(
                identity_b.root
            )
        ):

            raise RuntimeError(
                "Production B identity path does not "
                "contain production_b."
            )

        # ----------------------------------------------------
        # VIDEO/AUDIO-ONLY CHARACTER REFERENCE CONTRACT
        # ----------------------------------------------------

        video_root = (
            root
            / "assets"
            / "references"
            / "video_only"
            / "videos"
        )
        audio_root = (
            root
            / "assets"
            / "references"
            / "audio_only"
            / "audio"
        )

        video_root.mkdir(parents=True, exist_ok=True)
        audio_root.mkdir(parents=True, exist_ok=True)

        video_file = video_root / "video_only.mp4"
        audio_file = audio_root / "audio_only.wav"
        video_file.write_bytes(b"fake-video")
        audio_file.write_bytes(b"fake-audio")

        manager = ReferenceManager(root)

        video_source = manager.resolve_character(
            "video_only"
        )
        audio_source = manager.resolve_character(
            "audio_only"
        )

        if not video_source["reference_video_paths"]:
            raise RuntimeError(
                "Video-only character references were not classified as provided."
            )

        if not audio_source["reference_audio_paths"]:
            raise RuntimeError(
                "Audio-only character references were not classified as provided."
            )

        print(
            "Reference media-only classification PASSED."
        )

        print(
            "Reference media path wiring PASSED."
        )

        print(
            "Production isolation wiring PASSED."
        )

        print(
            "Reference and production wiring validation PASSED."
        )


if __name__ == "__main__":
    main()
