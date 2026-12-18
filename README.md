# Christmas Hats, Same People

A local photo-editing experiment: add Christmas hats to a group photograph while keeping the reviewed facial pixels exactly as they were.

## The ten-minute version

The starting thought was simple: a generative editor or ChatGPT could probably put Christmas hats on everyone in about ten minutes. The result could look wonderfully natural, with convincing fur, lighting and shadows.

My concern was more personal: I wanted the people in the photograph to remain us. A slightly different smile, eye shape or facial proportion can make a familiar face feel wrong, even when the overall picture looks excellent. I did not want a festive reinterpretation of my friends and myself.

That became the objective of this project: preserve the photograph and build the hats around the people.

## Thinking like a Photoshop user

I used to love editing photographs in Photoshop. The workflow I wanted was familiar: keep the original layer, put accessories on separate layers, transform them, work on masks, adjust colours and blend the edges.

This project explores how much of that workflow I could express through natural language and implement with today's tools. Instructions such as "lower this brim", "make the hat a little wider", "put this person in front" or "close the gap sideways, without pulling the hat down" drove many of the changes.

Natural language helped turn those intentions into code quickly. My Photoshop knowledge still mattered. I needed to recognise a bad mask, incorrect layer order, a floating brim, an exposed strip of hair or a white trim that was too bright. My computer vision and computer science background helped translate those observations into geometry, alpha compositing, immutable data and checks that a program could enforce.

The result was a collaboration between visual judgement, domain knowledge and natural-language programming. It was not a single successful prompt.

| Photoshop idea | Implementation here |
|---|---|
| Original layer | Immutable decoded RGB image and unchanged source file |
| Accessory layers | Separate transparent hat assets |
| Layer masks | Reviewed face protection and authorised edit regions |
| Free Transform / Warp | Position, scale, rotation and fitted brim curves |
| Layer order | Explicit back-to-front compositing |
| Colour adjustments | Per-person exposure, saturation and colour matching |
| Edge and shadow work | Alpha cleanup, fur integration and limited contact shadows |
| Checking the result | NumPy pixel comparisons and PNG reload validation |

## What the preservation guarantee actually means

Every render starts from the original decoded photograph. The application never uses a regenerated whole photograph as its final output.

Only pixels in the authorised accessory and contact-shadow regions may change. Protected pixels always take priority over a hat, even if that leaves an awkward edge that needs further fitting.

The guarantee applies to the **current reviewed protection mask**. The program cannot decide whether a user accidentally released part of a face. During fitting, upper-forehead and scalp coverage was explicitly reviewed; reducing protection authorises changes in those pixels. Eyes, expressions, glasses and other features stay exact wherever they remain protected.

When both eyes are protected, their original pixels remain at their original coordinates. We are preserving their appearance and spacing in the source image, rather than asking a model to reproduce something visually similar.

Exports must pass these checks:

- Zero changed pixels inside the protection mask.
- Zero changed pixels outside the authorised edit mask.
- No overlap between authorised edit regions and facial protection.
- Identical image dimensions.
- Lossless PNG export, reloaded and checked against the original decoded image.

Export is blocked when the preservation checks fail. These checks prove pixel preservation within the chosen masks; they do not prove that the masks are anatomically correct or that the hats look realistic.

## How the experiment developed

1. **Detect and protect.** Multiscale face detection and facial landmarks located the people, including smaller faces in the background. Conservative masks provided the starting protection.
2. **Place the hats.** Transparent assets were positioned and fitted to head contours. Manual position, size and rotation controls remained essential.
3. **Review each person.** We adjusted brim height, width, hairline contact and overlapping layers. Several apparent hat problems turned out to be mask problems.
4. **Make masks editable.** Protect/unprotect brushes, zoom, pan, Apply, Undo, Redo and saved checkpoints made precise corrections possible. Editing and saving problems found during use were fixed along the way.
5. **Work on integration.** Photographic assets, local lighting adjustments, conservative landmark-based crown orientation, translucent-edge cleanup and contact shading improved the result.
6. **Validate repeatedly.** Pixel checks accompanied rendering and export. Saved projects were reopened to verify that they reproduced their checkpoint PNGs.

We also explored accessory-only local diffusion on an NVIDIA RTX 4070 Laptop GPU. Generated crops were restricted by masks and composited back onto the original. The later deterministic realism pass reused photographic assets without regenerating any people.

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
