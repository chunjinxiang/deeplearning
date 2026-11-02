"""Explicit desktop smoke test. Synthetic clicks stay in an isolated test fixture.

Not collected by unittest discovery. Opens and closes its own Tk window.
"""
from pathlib import Path
from copy import deepcopy
import json
import sys
import tkinter as tk
import uuid
import ctypes
from ctypes import wintypes

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from courtvision.landmark_annotations import Dataset, digest_file, read_image, read_json, write_json, project_path
from tools.annotate_court_landmarks import LandmarkApp


def capture_own_window(root, path):
    """Render this window's client area directly; never capture other desktop windows."""
    from PIL import Image
    user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
    user32.GetParent.argtypes = [wintypes.HWND]
    user32.GetParent.restype = wintypes.HWND
    user32.GetDC.argtypes = [wintypes.HWND]
    user32.GetDC.restype = wintypes.HDC
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC,ctypes.c_int,ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC,wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    user32.ReleaseDC.argtypes = [wintypes.HWND,wintypes.HDC]
    user32.PrintWindow.argtypes = [wintypes.HWND,wintypes.HDC,wintypes.UINT]
    gdi32.GetDIBits.argtypes = [wintypes.HDC,wintypes.HBITMAP,wintypes.UINT,wintypes.UINT,
                              ctypes.c_void_p,ctypes.c_void_p,wintypes.UINT]
    hwnd = user32.GetParent(root.winfo_id())
    width,height = root.winfo_width(),root.winfo_height()
    dc = user32.GetDC(hwnd)
    memory = gdi32.CreateCompatibleDC(dc)
    bitmap = gdi32.CreateCompatibleBitmap(dc,width,height)
    old = gdi32.SelectObject(memory,bitmap)
    try:
        if not user32.PrintWindow(hwnd,memory,1):
            raise OSError('PrintWindow could not render the annotation window.')
        gdi32.SelectObject(memory,old)
        class Header(ctypes.Structure):
            _fields_ = [('size',wintypes.DWORD),('width',wintypes.LONG),('height',wintypes.LONG),
                        ('planes',wintypes.WORD),('bits',wintypes.WORD),('compression',wintypes.DWORD),
                        ('bytes',wintypes.DWORD),('xppm',wintypes.LONG),('yppm',wintypes.LONG),
                        ('used',wintypes.DWORD),('important',wintypes.DWORD)]
        info = Header(ctypes.sizeof(Header),width,-height,1,32,0,0,0,0,0,0)
        buffer = ctypes.create_string_buffer(width*height*4)
        if not gdi32.GetDIBits(memory,bitmap,0,height,buffer,ctypes.byref(info),0):
            raise OSError('Could not read the annotation window bitmap.')
        Image.frombuffer('RGB',(width,height),buffer.raw,'raw','BGRX',0,1).save(path)
    finally:
        gdi32.SelectObject(memory,old)
        gdi32.DeleteObject(bitmap)
        gdi32.DeleteDC(memory)
        user32.ReleaseDC(hwnd,dc)


def main():
    folder = project_path('outputs/integration/landmark_tool_validation')/('gui_'+uuid.uuid4().hex[:8])
    dataset = Dataset(folder)
    originals = []
    for name in ('candidate_000.jpg','candidate_010.jpg'):
        path = project_path('data/court_keypoints_outdoor/candidates')/name
        originals.append((path,digest_file(path)))
        dataset.add_image(read_image(path),dict(kind='GUI_TEST_ONLY_NOT_TRAINING',path=str(path)), 'test_fixture')
    real_dataset = Dataset()
    video_entry = next(e for e in real_dataset.entries if e['source'].get('video') == 'IMG_3110.MOV')
    video_path = real_dataset.image_path(video_entry)
    originals.append((video_path,digest_file(video_path)))
    dataset.add_image(real_dataset.load_image(video_entry),dict(kind='GUI_TEST_ONLY_NOT_TRAINING',
        path=str(video_path)), 'test_fixture')
    root = tk.Tk()
    app = LandmarkApp(root,dataset)
    errors = []
    root.report_callback_exception = lambda typ,value,trace: errors.append(str(value))
    app.error = lambda exc: errors.append(str(exc))
    root.update()
    checks = []
    try:
        app.canvas.event_generate('<MouseWheel>', x=400, y=280, delta=120)
        root.update()
        app.canvas.event_generate('<ButtonPress-3>',x=350,y=250)
        app.canvas.event_generate('<B3-Motion>',x=375,y=265)
        root.update()
        expected = [round(v,4) for v in app.viewport.to_image(420,310)]
        app.canvas.event_generate('<Button-1>',x=420,y=310)
        root.update()
        np.testing.assert_allclose(app.editor.document['landmarks'][0]['xy'],expected,atol=.0001)
        checks.append('mouse click after zoom and pan preserves original pixel coordinates')
        app.selection.set('B')
        app.mark('not_visible')
        app.selection.set('C')
        app.mark('uncertain')
        app.selection.set('D')
        app.mark('not_visible')
        root.update()
        before = deepcopy(app.editor.document['landmarks'])
        app.reset()
        app.undo()
        assert app.editor.document['landmarks'] == before
        app.reviewed.set(True)
        app.notes.set('AUTOMATED GUI TEST ONLY: arbitrary test click, not court ground truth.')
        assert app.save()
        final,_,preview = dataset.paths(app.editor.entry)
        doc = read_json(final)
        assert doc['landmarks'][1]['xy'] is None and doc['landmarks'][2]['state']=='uncertain'
        assert read_image(preview).shape == app.image.shape
        checks.append('partial reviewed JSON, hidden/uncertain nulls, undo/reset and native PNG saved')
        app.navigate(1)
        root.update()
        assert app.index == 1
        app.navigate(-1)
        root.update()
        assert app.editor.document['landmarks'] == before
        checks.append('previous/next reload saved point states')
        app.navigate(2)
        root.update()
        assert app.image.shape[:2] == (2160,3840)
        app.canvas.event_generate('<MouseWheel>',x=400,y=280,delta=120)
        root.update()
        native = [round(v,4) for v in app.viewport.to_image(420,310)]
        app.canvas.event_generate('<Button-1>',x=420,y=310)
        root.update()
        np.testing.assert_allclose(app.editor.document['landmarks'][0]['xy'],native,atol=.0001)
        assert app.save()
        app.navigate(-2)
        root.update()
        checks.append('native 3840x2160 video frame supports mouse placement and saving')
        # Render this window directly, even if another window overlaps it.
        try:
            capture_own_window(root,folder/'popup.png')
            screenshot = str(folder/'popup.png')
        except (ImportError,OSError) as exc:
            screenshot = f'not captured: {exc}'
        app.close()
        root = tk.Tk()
        app = LandmarkApp(root,Dataset(folder))
        root.update()
        assert app.editor.document['landmarks'] == before
        checks.append('window reopen resumes session/draft')
        assert all(digest_file(path)==sha for path,sha in originals)
        assert not errors, errors
        checks.append('original source photos unchanged; no Tk callback errors')
        report = dict(passed=True, checks=checks, screenshot=screenshot, fixture=str(folder),
                      note='Synthetic UI test only; no training labels created or reviewed in the real dataset.')
        write_json(folder/'result.json',report)
        write_json(folder.parent/'gui_result.json',report)
        print(json.dumps(report,indent=2))
    finally:
        try:
            root.destroy()
        except tk.TclError:
            pass


if __name__ == '__main__':
    main()
