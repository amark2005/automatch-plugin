# automatch-plugin
Davinci resolve Automatch plugin

# Setup
pip install numpy opencv-python
Save the script into Resolve's Scripts folder:
Linux: ~/.local/share/DaVinciResolve/Fusion/Scripts/Utility/
macOS: ~/Library/Application Support/Blackmagic Design/DaVinci Resolve/Fusion/Scripts/Utility/
Windows: %APPDATA%\Blackmagic Design\DaVinci Resolve\Support\Fusion\Scripts\Utility\
Create two serial nodes on a clip and label them AM_CDL, then AM_LUT. Put them after any color-space transform.
Run it from Workspace → Scripts → AutoMatch after setting REFERENCE. To run it externally, set RESOLVE_SCRIPT_API, RESOLVE_SCRIPT_LIB and PYTHONPATH, then use python3 AutoMatch.py --ref ref.jpg --dry-run.
# Safeguards
Scope: only AM_* nodes are touched. A node labeled AM_LOCK freezes its clip.
Two-stage grade: an editable CDL, then a LUT that corrects only the residual, with strength sliders and skin protection.
Never makes things worse: it skips clips that are too different from the reference or show no predicted gain, and --verify re-measures the render and reverts if it is worse.
Atomic per clip: any failure restores the previous values.
Safe batch runs: re-runs skip unchanged clips (--force overrides), --rollback neutralizes everything, and the playhead and page are restored afterwards.
Black bars and wrong frames: letterbox pixels are masked, and samples are rejected if the playhead lands on a different clip.
# Limits
Resolve cannot create or label nodes through the API. --template your.drx can auto-install them, but it replaces the grade on single-node clips, so use it only on clips you have not graded.
The match is computed in the viewer's output space. Color-managed projects need the AM nodes after the transform.
Run --dry-run on one clip first. Even perfection should be rehearsed.
