"""Project-local video discovery and resolution, independent of the working directory.

Bare filenames select data/videos. Explicit absolute or project-relative paths
remain available to existing dataset/tool callers; there is no basename search
or fallback to Downloads, old video directories, or another recording.
"""
from pathlib import Path


# An allowed container/suffix is not a codec guarantee. inspect_video performs
# the actual OpenCV decode and metadata validation before processing.
VIDEO_SUFFIXES = frozenset({
    ".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm", ".wmv",
    ".mpg", ".mpeg", ".mpe", ".m1v", ".m2v", ".ts", ".mts", ".m2ts",
})
UNINDEXED_MPEG_SUFFIXES = frozenset({".mpg", ".mpeg", ".mpe", ".m1v", ".m2v", ".ts", ".mts", ".m2ts"})


def get_project_root():
    """Locate this checkout from the installed module, never from Path.cwd()."""
    return Path(__file__).resolve().parents[1]


def video_directory():
    """Return the canonical test-video directory without creating files on read."""
    return get_project_root() / "data" / "videos"


def available_videos():
    """List supported files directly inside data/videos, sorted by filename."""
    folder = video_directory()
    if not folder.is_dir():
        return []
    return sorted((p for p in folder.iterdir()
                   if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES),
                  key=lambda p: (p.name.casefold(), p.name))


def resolve_video_path(value):
    """Resolve a filename, project-relative path or explicit absolute path.

    A bare filename always means data/videos/<filename>, even if a same-named
    file exists in the current directory. Relative paths containing directories
    are anchored to this checkout. Use an absolute path for external files.
    Missing files never trigger a fallback to a different video.
    """
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("Select a nonempty video filename, for example VIDEO_NAME = 'game.mp4'.")
    path = Path(value).expanduser()
    if path.suffix.lower() not in VIDEO_SUFFIXES:
        raise ValueError(f"Unsupported video extension {path.suffix or '(none)'!r}: {value}. "
                         f"Supported extensions: {', '.join(sorted(VIDEO_SUFFIXES))}.")
    if not path.is_absolute():
        if path.drive:
            raise ValueError("Drive-relative video paths are ambiguous; use an absolute path or filename.")
        root = get_project_root()
        path = (video_directory() if len(path.parts) == 1 else root) / path
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Relative video paths must stay inside the project; use an absolute path for external files.")
    path = path.resolve()
    if not path.is_file():
        names = ", ".join(p.name for p in available_videos()) or "(none)"
        raise FileNotFoundError(f"Video file not found: {path}\n"
                                f"Copy the video into {video_directory()} and set VIDEO_NAME to its filename.\n"
                                f"Available videos: {names}")
    return path
