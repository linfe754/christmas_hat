import os
os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['GRADIO_TEMP_DIR'] = str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'outputs/gradio_cache')

import gradio as gr

from .catalog import STYLES, load_asset
from . import projects, mask_editor
from .editor import ROOT, load_team_photo, render, save, update_hat, mix_styles, reset_hats
from .masks import overlay_protection
from .mask_canvas import MaskCanvas


def require_session(session):
    if session is None:
        raise gr.Error('Prepare a local photograph or open a saved project first. See SETUP.md.')


def controls(session, index):
    require_session(session)
    p = session.placements[int(index)]
    return p.center_x, p.bottom_y, p.width, p.angle, session.enabled[int(index)], session.styles[int(index)]


def qa_text(report):
    text = (f"**QA: {report['status']}** | Faces: {report['detected_faces']} | "
            f"Hats: {report['accessories_added']} | Protected pixels changed: "
            f"**{report['modified_facial_pixels']}** | Unauthorised pixels changed: "
            f"**{report['unauthorised_modified_pixels']}**")
    if report.get('clipped_accessory_pixels', 0):
        text += '\n\nPart of a hat touches protected pixels and was clipped. Move it upward or sideways, or reduce its size.'
    if 'authorised_upper_pixels_covered' in report:
        text += f"\n\nAuthorised upper-forehead/scalp pixels covered by hats: {report['authorised_upper_pixels_covered']}."
    if 'mask_pixels_removed' in report:
        text += f"\n\nMask review: {report['mask_pixels_added']} protected pixels added; **{report['mask_pixels_removed']} pixels released** relative to the saved review reference."
    if report.get('png_reload_status'):
        text += '\n\nExported PNG reload: **PASS**.'
    return text


def initialize():
    recent = projects.recent_manifest()
    prepared = all((ROOT/'outputs'/name).exists() for name in ['detections.json','protection_report.json','placements.json','protection_mask.png'])
    if not recent and not prepared:
        return (None, None, None, None, gr.Dropdown(choices=[], value=None),
                0, 0, 1, 0, False, 'classic',
                'No local photo is prepared yet. Follow SETUP.md to prepare your own photo, or open a saved project. No personal photographs are bundled.', None)
    session = projects.load_project(recent) if recent else load_team_photo()
    return populate(session)


def populate(session):
    mask_editor.ensure_history(session)
    edited, _, qa = render(session)
    choices = [(f'Person {i+1}', i) for i in range(len(session.placements))]
    return (session, session.original, edited, mask_editor.review_image(session),
            gr.Dropdown(choices=choices, value=0), *controls(session, 0), qa_text(qa), None)


def apply(session, index, x, y, width, angle, enabled, style_id):
    require_session(session)
    try:
        session = update_hat(session, int(index), x, y, width, angle, enabled, style_id)
        edited, _, qa = render(session)
        return session, edited, qa_text(qa), None
    except ValueError as error:
        raise gr.Error(str(error)) from error


def export(session, index, x, y, width, angle, enabled, style_id):
    require_session(session)
    try:
        session = update_hat(session, int(index), x, y, width, angle, enabled, style_id)
        path, qa = save(session)
        edited, _, _ = render(session)
        return session, edited, qa_text(qa), str(path)
    except ValueError as error:
        raise gr.Error(str(error)) from error


def reset(session, index):
    require_session(session)
    session = reset_hats(session)
    edited, _, qa = render(session)
    return session, edited, *controls(session, index), qa_text(qa), None



def mix(session, index):
    require_session(session)
    session = mix_styles(session)
    edited, _, qa = render(session)
    return session, edited, *controls(session, index), qa_text(qa), None



def save_editing_project(session, index, x, y, width, angle, enabled, style_id, name):
    require_session(session)
    try:
        session = update_hat(session, int(index), x, y, width, angle, enabled, style_id)
        manifest = projects.save_project(session, name)
        session = projects.load_project(manifest)
        projects.remember_project(manifest)
        edited, _, qa = render(session)
        return (session, edited, qa_text(qa), None,
                gr.Dropdown(choices=projects.choices(), value=manifest.parent.name),
                f'Saved and verified **{str(name or '').strip() or "Untitled project"}**. Reopening reproduces the PNG exactly.\n\nFolder: `{manifest.parent}`')
    except (ValueError, OSError, KeyError) as error:
        raise gr.Error(str(error)) from error


def open_editing_project(identifier):
    try:
        if not identifier:
            raise ValueError('Choose a saved project first.')
        manifest = projects.child(ROOT/'outputs/projects', identifier)/'project.json'
        session = projects.load_project(manifest)
        projects.remember_project(manifest)
        return (*populate(session), f'Opened and verified project `{identifier}`. The saved PNG is reproduced exactly.')
    except (ValueError, OSError, KeyError) as error:
        raise gr.Error(str(error)) from error


def refresh_projects():
    return gr.Dropdown(choices=projects.choices(), value=None)



def mask_refresh(session, person, mode, zoom, pan_x, pan_y):
    if session is None:
        return None, None, 'Prepare a local photograph first. See SETUP.md.'
    value, mapping = mask_editor.view(session, person, mode, zoom, pan_x, pan_y)
    added = int(__import__('numpy').count_nonzero(session.protection & ~session.mask_reference))
    removed = int(__import__('numpy').count_nonzero(session.mask_reference & ~session.protection))
    message = (f'Protected pixels added: **{added}** · Released: **{removed}** · '
               f'Undo: {len(session.mask_undo)} · Redo: {len(session.mask_redo)}. '
               'Pink remains protected; teal shows released areas. Changes are checked at original resolution.')
    return value, mapping, message


def mask_result(session, person, mode, zoom, pan_x, pan_y):
    value, mapping, message = mask_refresh(session, person, mode, zoom, pan_x, pan_y)
    edited, _, qa = render(session)
    return session, edited, mask_editor.review_image(session), qa_text(qa), None, value, mapping, message


def paint_mask(session, drawing, mapping, person, mode, zoom, pan_x, pan_y):
    require_session(session)
    try:
        if not mask_editor.apply_strokes(session, drawing, mapping):
            result = list(mask_result(session, person, mode, zoom, pan_x, pan_y))
            result[-1] += ' **No mask pixels changed. Use the green/red brush, then Apply.**'
            return tuple(result)
        mask_editor.save_recovery(session)
        return mask_result(session, person, mode, zoom, pan_x, pan_y)
    except ValueError as error:
        raise gr.Error(str(error)) from error


def undo_mask(session, person, mode, zoom, pan_x, pan_y):
    require_session(session)
    mask_editor.undo(session)
    return mask_result(session, person, mode, zoom, pan_x, pan_y)


def redo_mask(session, person, mode, zoom, pan_x, pan_y):
    require_session(session)
    mask_editor.redo(session)
    return mask_result(session, person, mode, zoom, pan_x, pan_y)


def reset_mask(session, person, mode, zoom, pan_x, pan_y):
    require_session(session)
    mask_editor.reset(session)
    return mask_result(session, person, mode, zoom, pan_x, pan_y)


def build_app():
    with gr.Blocks(title='Local Christmas Hats', analytics_enabled=False) as demo:
        gr.Markdown('# Local Christmas Hats\nAdjust hats while preserving the reviewed facial protection masks.')
        session = gr.State()
        with gr.Row():
            original = gr.Image(label='Original photograph', format='png', interactive=False, buttons=['fullscreen'])
            edited = gr.Image(label='Edited preview', format='png', interactive=False, buttons=['fullscreen'])
        status = gr.Markdown()
        with gr.Row():
            person = gr.Dropdown(label='Select person (numbered from left to right)', choices=[], type='value')
            style = gr.Dropdown(label='Hat style', choices=[(v.label, k) for k, v in STYLES.items()], value='classic')
            enabled = gr.Checkbox(label='Include this hat', value=True)
        with gr.Row():
            x = gr.Number(label='Horizontal centre (pixels)', precision=1)
            y = gr.Number(label='Bottom edge (pixels; smaller moves up)', precision=1)
            width = gr.Number(label='Width (pixels)', minimum=1, precision=0)
            angle = gr.Slider(-90, 90, value=0, step=0.5, label='Rotation (degrees)')
        with gr.Row():
            apply_button = gr.Button('Apply & preview', variant='primary')
            export_button = gr.Button('Validate & export PNG')
            mix_button = gr.Button('Mix styles & auto-fit')
            reset_button = gr.Button('Reset all hats')
        download = gr.File(label='Validated lossless PNG', interactive=False)
        with gr.Accordion('Save or reopen an editing project', open=True):
            project_name = gr.Textbox(label='Project name', value='Team Christmas photo')
            project_save = gr.Button('Save project checkpoint')
            recent = projects.recent_manifest()
            project_picker = gr.Dropdown(label='Saved projects', choices=projects.choices(),
                                         value=recent.parent.name if recent else None)
            with gr.Row():
                project_open = gr.Button('Open saved project')
                project_refresh = gr.Button('Refresh project list')
            project_status = gr.Markdown('Projects include the original photo, protection masks, hat assets and all adjustments. '
                                         'Keep the whole project folder together. Your last saved or opened project loads on restart.')
        gr.Markdown('Select a person, change the controls, then apply. Export also applies the selected controls. '
                    'Protected pixels always take priority; a hat may be clipped if moved over them. '
                    'Preview images are PNG; export keeps the original dimensions.')
        gr.Markdown('Mix styles assigns a varied set and restores automatic placement. The saved fitted set loads automatically. Reset restores that set. Your existing protection masks stay unchanged.')
        with gr.Accordion('Edit protection masks', open=False):
            gr.Markdown('Paint **green to Protect** or **red to Unprotect** using the colour swatches. '
                        'Brush size is adjustable in the canvas toolbar. Click Apply mask strokes to update the hat preview. '
                        'Keep faces, ears and glasses pink wherever they must remain unchanged. '
                        'The eraser clears pending strokes; use Undo mask change to reverse committed edits.')
            with gr.Row():
                mask_mode = gr.Radio(['Selected person','Whole photo'], value='Selected person', label='Mask view')
                mask_zoom = gr.Slider(1,8,value=1.5,step=.5,label='Mask zoom')
            with gr.Row():
                mask_pan_x = gr.Slider(-100,100,value=0,step=1,label='Pan left / right')
                mask_pan_y = gr.Slider(-100,100,value=0,step=1,label='Pan up / down')
            mask_mapping = gr.State()
            mask_canvas = MaskCanvas(label='Green: Protect · Red: Unprotect', type='numpy', image_mode='RGBA',
                                         sources=[], transforms=[], format='png', height=700, fixed_canvas=False,
                                         brush=gr.Brush(default_size=12,colors=['#22c55e','#ef4444'],default_color='#22c55e',color_mode='fixed'),
                                         eraser=gr.Eraser(default_size=12),layers=False)
            with gr.Row():
                mask_apply = gr.Button('Apply mask strokes',variant='primary')
                mask_undo = gr.Button('Undo mask change')
                mask_redo = gr.Button('Redo mask change')
                mask_reset = gr.Button('Reset to saved mask')
            mask_info = gr.Markdown()
            gr.Markdown('Save project checkpoint to keep the edited mask and its review reference. '
                        'Reset to saved mask can itself be undone.')
        with gr.Accordion('Browse hat styles', open=False):
            gr.Gallery(value=[(load_asset(ROOT, key), value.label) for key, value in STYLES.items() if (ROOT/'assets'/value.filename).exists()],
                       label='Local hat collection', columns=3, height=450, format='png', interactive=False)
        with gr.Accordion('Review protection and person numbers', open=False):
            protected = gr.Image(label='Pink = protected pixels (diagnostic only)', format='png', interactive=False)
            gr.Image(value=str(ROOT / 'outputs/detection_preview.png') if (ROOT / 'outputs/detection_preview.png').exists() else None, label='Person numbers', format='png', interactive=False)
        gr.Markdown('Hat assets: [PNGimg.com](https://pngimg.com/images/christmas/santa_hat), '
                    '[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/); locally rotated, resized and composited. '
                    'This asset is for noncommercial use.')
        inputs = [session, person, x, y, width, angle, enabled, style]
        outputs = [session, edited, status, download]
        view_inputs = [session, person, mask_mode, mask_zoom, mask_pan_x, mask_pan_y]
        view_outputs = [mask_canvas, mask_mapping, mask_info]
        mask_outputs = [session, edited, protected, status, download, mask_canvas, mask_mapping, mask_info]
        loaded = demo.load(initialize, outputs=[session, original, edited, protected, person, x, y, width, angle, enabled, style, status, download])
        loaded.then(mask_refresh, inputs=view_inputs, outputs=view_outputs, concurrency_id='editor')
        saved_project = project_save.click(save_editing_project, inputs=[*inputs, project_name],
                           outputs=[*outputs, project_picker, project_status], concurrency_limit=1, concurrency_id='editor')
        saved_project.then(mask_refresh, inputs=view_inputs, outputs=view_outputs, concurrency_id='editor')
        opened_project = project_open.click(open_editing_project, inputs=[project_picker],
                           outputs=[session, original, edited, protected, person, x, y, width, angle, enabled, style, status, download, project_status],
                           concurrency_limit=1, concurrency_id='editor')
        opened_project.then(mask_refresh, inputs=view_inputs, outputs=view_outputs, concurrency_id='editor')
        mask_apply.click(paint_mask, inputs=[session, mask_canvas, mask_mapping, person, mask_mode, mask_zoom, mask_pan_x, mask_pan_y],
                          outputs=mask_outputs, concurrency_id='editor', concurrency_limit=1)
        for control in [mask_mode, mask_zoom, mask_pan_x, mask_pan_y]:
            control.change(mask_refresh, inputs=view_inputs, outputs=view_outputs, concurrency_id='editor', trigger_mode='always_last')
        mask_undo.click(undo_mask, inputs=view_inputs, outputs=mask_outputs, concurrency_id='editor')
        mask_redo.click(redo_mask, inputs=view_inputs, outputs=mask_outputs, concurrency_id='editor')
        mask_reset.click(reset_mask, inputs=view_inputs, outputs=mask_outputs, concurrency_id='editor')
        project_refresh.click(refresh_projects, outputs=[project_picker])
        person_changed = person.input(controls, inputs=[session, person], outputs=[x, y, width, angle, enabled, style], concurrency_id='editor')
        person_changed.then(mask_refresh, inputs=view_inputs, outputs=view_outputs, concurrency_id='editor')
        apply_button.click(apply, inputs=inputs, outputs=outputs, concurrency_limit=1, concurrency_id='editor')
        export_button.click(export, inputs=inputs, outputs=outputs, concurrency_limit=1, concurrency_id='editor')
        mix_button.click(mix, inputs=[session, person],
                         outputs=[session, edited, x, y, width, angle, enabled, style, status, download], concurrency_limit=1, concurrency_id='editor')
        reset_button.click(reset, inputs=[session, person],
                           outputs=[session, edited, x, y, width, angle, enabled, style, status, download], concurrency_limit=1, concurrency_id='editor')
    return demo


if __name__ == '__main__':
    build_app().queue(default_concurrency_limit=1).launch(
        server_name='127.0.0.1', server_port=int(os.environ.get('CHRISTMAS_HATS_PORT', '7860')), share=False, inbrowser=True,
        allowed_paths=[str(ROOT / 'outputs')], ssr_mode=False, footer_links=[])
