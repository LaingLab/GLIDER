# Animal Annotator: label frames and train a model

The Animal Annotator turns your own videos into a trained YOLO model. You pull
frames out of videos, label the animals in them, and train, all in one window.
Then you track your recordings with the result in
[Batch Pose Tracking](tracking.md).

Open it from **Tools → Animal Annotator**.

!!! note "Training needs the vision extra"
    Labelling works on any install. Training a model, and the **Auto** outline
    tool, need Ultralytics and PyTorch: `pip install glider[vision]`. Without
    them the window says so, and **Train Model…** stays off.

## 1. Make a project

Click **New Project…** on the empty window, or use **File → New Project…**.

- **Pose: keypoints.** You click body parts (nose, ears, tail base, and so on)
  on each animal. Pick a skeleton template, or make your own with
  **Skeleton…**. The names and order you choose here are written into every
  CSV the trained model produces later, so settle them before you label much.
- **Instance segmentation: outlines.** You draw an outline around each animal
  (or each object class, such as pups).

A project is a folder. It holds the frames, the labels and every training run,
so reopen it later with **Open Project…**.

## 2. Add frames

**Add Images / Videos…** takes image files, or pulls frames out of videos:

- **Most varied** picks frames that look different from each other, which is
  the better choice for training.
- **Evenly spaced** takes frames at a fixed interval.

You can top up a video later; frames you already have are not added twice.

## 3. Label

Click a frame in the grid to open the editor:

- **Pose:** place each keypoint on every animal in the frame.
- **Segmentation:** draw outlines by hand, or use the **Auto** tool, where a
  click or a box asks Segment Anything to propose the outline. The first use
  downloads the Segment Anything model, once per machine.

Labels save as you go. **Skip** marks a frame that should not be used, for
example a blurred one. **Esc** goes back to the grid.

## Train, validation and test

Every frame belongs to one split, shown in the grid and in the **Video**
filter:

- **With one video,** frames are split at random: about 70% train, 20%
  validation, 10% test.
- **With several videos,** a whole video goes to one split, so the model is
  checked on a session it never saw during training. The second video you add
  usually becomes the validation video.

Training needs labelled frames in **both** train and validation. If you label
only the validation video, Train stops and names the videos to fix. Label some
frames from a training video too, or select frames in the grid and move them
with **Move to Train**.

## 4. Train

**Train Model…** exports the dataset and trains a YOLO model in the background.
You can keep labelling while it runs. The dialog shows the epoch and an
estimate of the time left. The first run downloads the starting weights.

Choose **Run on** carefully. **CPU** works everywhere but is much slower than a
GPU.

When training finishes, the model is `runs/<run>/weights/best.pt` inside the
project. Click **Track videos with this model…** to open Batch Pose Tracking
with it already selected.

## See also

- [Tracking](tracking.md): Batch Pose Tracking and its output files
- [Pose models](pose-models.md): which model formats GLIDER runs
- [Behavior Analysis](behavior.md): classify behaviour from the tracked keypoints
