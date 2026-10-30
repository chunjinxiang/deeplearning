"""Application entry-point skeleton, not a working dashboard or inference demo.

Run from the project root: python -m app.main
Later implementation must load reviewed checkpoints and their exact preprocessing.
"""


def main():
    # Import the same model factory used by the shooting notebooks.
    # No duplicate model architecture, checkpoint loading or predictions here.
    from courtvision.video_classifier import make_head

    print("CourtVision app skeleton — dashboard/live demo not implemented.")
    print("Shared classifier factory:", make_head.__module__ + "." + make_head.__name__)
    print("Candidate architectures: mlp, temporal_cnn. Neither is loaded by this skeleton.")


if __name__ == "__main__":
    main()
