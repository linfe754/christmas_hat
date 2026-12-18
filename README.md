# Christmas Hats, Same People

A local photo-editing experiment: add Christmas hats to a group photograph while keeping the reviewed facial pixels exactly as they were.

## The ten-minute version

The starting thought was simple: a generative editor or ChatGPT could probably put Christmas hats on everyone in about ten minutes. The result could look wonderfully natural, with convincing fur, lighting and shadows.

My concern was more personal: I wanted the people in the photograph to remain us. A slightly different smile, eye shape or facial proportion can make a familiar face feel wrong, even when the overall picture looks excellent. I did not want a festive reinterpretation of my friends and myself.

That became the objective of this project: preserve the photograph and build the hats around the people.

## Thinking like a Photoshop user

I used to love editing photographs in Photoshop. The workflow I wanted was familiar: preserve the original layer, add accessories on separate layers, transform them, refine masks, then match colours and blend the edges.

I explored how much of that I could express through natural language: "lower this brim", "make the hat wider", "put this person in front" or "close the gap sideways, without pulling the hat down". I shared close-up screenshots, reviewed each person and pointed out what still looked wrong.

I also worked directly in the interface. I adjusted position, size and rotation through numeric controls, and used the Protect/Unprotect brushes to refine masks myself. We went back and forth between my manual edits, visual feedback and code changes. Several apparent hat problems turned out to be mask problems, which I corrected by brushing the boundary.

My Photoshop experience helped me recognise floating hats, incorrect overlaps, exposed hair and trims that were too bright. My computer vision and computer science background helped translate those observations into geometry, alpha compositing and deterministic checks. Natural language made implementation faster, while my own visual judgement and hands-on adjustments remained part of the editing process.

## Face protection, with a precise boundary

Every render starts from the original decoded photograph. Separate hat layers are transformed and composited only inside authorised accessory and contact-shadow regions.

The guarantee applies to the **current reviewed protection mask**. Protected pixels override the hats. Releasing mask pixels authorises changes there; upper-forehead and scalp coverage was explicitly reviewed during fitting. The program cannot know whether I accidentally unprotected part of a face.

Where both eyes remain protected, their pixels stay at their original coordinates, preserving their appearance and spacing exactly.

Export is blocked unless these checks pass:

- Zero changed pixels inside protection or outside authorised edit regions.
- No overlap between authorised edits and protection.
- Original dimensions retained.
- Lossless PNG reloaded and validated against the original decoded image.

These checks prove preservation within the reviewed masks. They do not prove that a mask is anatomically correct or that a hat looks natural.

## How we worked through it

We started with multiscale face detection, landmarks and conservative masks. Automatic placement gave us a starting point; I then reviewed all seven people and iterated on brim height, width, tilt and layer order through a mixture of instructions, numeric adjustments and brushing.

The interface grew around that interaction: zoom, pan, Apply, Undo, Redo and saved checkpoints made precise corrections practical. Photographic assets, local colour matching, conservative crown orientation and fur-edge work improved integration. Pixel validation accompanied rendering and export, and saved projects were reopened to check reproducibility.

We also explored masked, accessory-only diffusion on an NVIDIA RTX 4070 Laptop GPU. Generated crops were composited back onto the original. The later deterministic realism pass reused photographic assets without regenerating people.

A separate oversized-prawn joke made its way into the process too. That edit stayed separate from the serious team photograph.

## The result and the trade-off

I am happy with the final team photograph. I also do not expect this asset-compositing MVP to match the seamless overall realism of the generated version we compared it with. Some hats can still look superimposed, especially around fur, hair and difficult overlaps.

The priority was knowing that my friends and I were not being redrawn inside the reviewed protection masks. If a more natural hat requires changing protected facial pixels, facial preservation wins.

We later compared the original with a separately GPT-generated version using aligned face crops, difference heatmaps, structural similarity and landmark displacement. Visible differences remained after accounting for alignment and colour. Those measurements quantify image differences; they are **not** a percentage of identity changed. Resizing, lighting, smoothing and detector uncertainty all affect the scores.

A surprising personal takeaway: this single static group photograph was harder to get right than my earlier face-video experiment. Seven heads at different angles, scales and depths created many small integration problems. The strict preservation requirement removed the easiest generative shortcuts. That is a reflection on these experiments, not a general benchmark comparing image and video editing.

## Current state

This is an experimental MVP, developed through iterative natural-language coding and visual review.

- Python, OpenCV, Pillow, NumPy and MediaPipe.
- Gradio interface on localhost.
- Editable protection masks and manual hat controls.
- Portable local project checkpoints.
- Optional, separate PyTorch/Diffusers GPU experiments.
- Windows and Python 3.12 are the tested target.
- **56 automated tests** passed at publication preparation, using synthetic fixtures.
- The reviewed seven-person export passed with **zero protected-pixel changes** and **zero unauthorised-pixel changes**.

Automatic placement remains a starting point. The polished team-specific adjustments are private local data, not a general solution that will transfer perfectly to every photograph. Photograph preparation currently uses command-line steps; browser upload and a general onboarding wizard are not implemented.

## Run it locally

Follow [SETUP.md](SETUP.md) for uv setup, explicit model and accessory downloads, photograph preparation and the Windows launcher.

```powershell
uv sync --locked
uv run --locked pytest -q
```

The main editor uses local computer vision and compositing; it does not require a paid API. Optional diffusion has a separate environment under `gpu/`.

## Privacy and repository contents

This repository is **text-only**. It contains no team photographs, generated pictures, screenshots, accessory images, saved photo projects, model weights or virtual environments. The publication checker rejects image files, binary content and embedded image data. Hat assets are downloaded separately for local use and remain Git-ignored.

Photo analysis, editing, inference and validation in the application run locally. Dependency, model and accessory downloads require network access. Images attached to or viewed in an AI chat are processed separately by that chat service; local application processing does not make the chat itself local.

Accessory artwork has recorded **CC BY-NC 4.0** terms, independently of any software-code licence. Attribution and dependency/model notes are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). A project-wide software licence has not yet been selected.
