"""Local Tkinter court-landmark annotator. No inference or training is run."""
from pathlib import Path
import argparse
import base64
import sys
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from courtvision.landmark_annotations import (Dataset, AnnotationEditor, Viewport, read_image,
    read_json, write_json, digest_file, project_path, geometry_warnings, GEOMETRY)


class LandmarkApp:
    def __init__(self, root, dataset):
        if not dataset.entries:
            raise ValueError('No images yet. Run tools/prepare_court_landmarks.py first, or use --image PATH.')
        self.root,self.dataset = root,dataset
        self.viewport = Viewport()
        self.pan_origin = None
        self.photo = None
        self.first_draw = True
        root.title('CourtVision — Court Landmark Annotation')
        root.geometry(f'{min(1360,root.winfo_screenwidth()-60)}x{min(860,root.winfo_screenheight()-100)}')
        root.minsize(900,600)
        self.status = tk.StringVar(value='Left-click: place point. Right-drag: pan. Wheel: zoom.')
        self.metadata = tk.StringVar()
        self.selection = tk.StringVar()
        self.click_state = tk.StringVar(value='visible')
        self.reviewed = tk.BooleanVar(value=False)
        self.geometry = tk.StringVar(value='unverified')
        self.notes = tk.StringVar()
        self.geometry_note = tk.StringVar()
        top = ttk.Frame(root,padding=7)
        top.pack(fill='x')
        for text,command in [('Previous [Left]',lambda:self.navigate(-1)),('Next [Right]',lambda:self.navigate(1)),
                             ('Save [Ctrl+S]',self.save),('Undo [Ctrl+Z]',self.undo),
                             ('Reset points',self.reset),('Fit [F]',self.fit),
                             ('Zoom +',lambda:self.zoom_center(1.25)),('Zoom -',lambda:self.zoom_center(.8))]:
            ttk.Button(top,text=text,command=command).pack(side='left',padx=2)
        ttk.Label(root,textvariable=self.metadata,padding=(9,2),wraplength=1300).pack(fill='x')
        main = ttk.Frame(root)
        main.pack(fill='both',expand=True)
        self.canvas = tk.Canvas(main,background='#20252b',highlightthickness=0)
        self.canvas.pack(side='left',fill='both',expand=True)
        self.image_item = self.canvas.create_image(0,0,anchor='nw')
        sidebar = ttk.Frame(main,width=355)
        sidebar.pack(side='right',fill='y')
        sidebar.pack_propagate(False)
        self.sidebar_view = tk.Canvas(sidebar,width=335,highlightthickness=0)
        scroll = ttk.Scrollbar(sidebar,orient='vertical',command=self.sidebar_view.yview)
        scroll.pack(side='right',fill='y')
        self.sidebar_view.pack(side='left',fill='both',expand=True)
        self.sidebar_view.configure(yscrollcommand=scroll.set)
        side = ttk.Frame(self.sidebar_view,padding=10)
        sidebar_item = self.sidebar_view.create_window(0,0,window=side,anchor='nw')
        side.bind('<Configure>',lambda event:self.sidebar_view.configure(scrollregion=self.sidebar_view.bbox('all')))
        self.sidebar_view.bind('<Configure>',lambda event:self.sidebar_view.itemconfigure(sidebar_item,width=event.width))
        ttk.Label(side,text='Landmarks — select an ID, then click',wraplength=310).pack(anchor='w')
        self.table = ttk.Treeview(side,columns=('state','xy'),show='tree headings',
                                 height=min(6,len(dataset.schema['landmarks'])),selectmode='browse')
        self.table.heading('#0',text='ID')
        self.table.column('#0',width=38,stretch=False)
        self.table.heading('state',text='Visibility')
        self.table.column('state',width=90,stretch=False)
        self.table.heading('xy',text='Native (x, y)')
        self.table.column('xy',width=164)
        self.table.pack(fill='x',pady=5)
        self.table.bind('<<TreeviewSelect>>',self.select_from_table)
        self.definition = tk.StringVar()
        ttk.Label(side,textvariable=self.definition,wraplength=305).pack(anchor='w',pady=5)
        ttk.Label(side,text='Click places:').pack(anchor='w')
        ttk.Combobox(side,textvariable=self.click_state,values=('visible','uncertain'),state='readonly').pack(fill='x')
        for text,state in [('Not visible / outside frame [H]','not_visible'),('Uncertain [U]','uncertain'),
                           ('Visible (existing point) [V]','visible'),('Clear selected','unlabeled')]:
            ttk.Button(side,text=text,command=lambda s=state:self.mark(s)).pack(fill='x',pady=2)
        ttk.Separator(side).pack(fill='x',pady=8)
        ttk.Checkbutton(side,text='I reviewed every point / visibility state',variable=self.reviewed).pack(anchor='w')
        ttk.Label(side,text='Compatibility with the CourtVision template:').pack(anchor='w',pady=(8,2))
        ttk.Combobox(side,textvariable=self.geometry,values=GEOMETRY,state='readonly').pack(fill='x')
        ttk.Label(side,text='Geometry evidence / differences:').pack(anchor='w')
        ttk.Entry(side,textvariable=self.geometry_note).pack(fill='x')
        ttk.Label(side,text='Annotation notes:').pack(anchor='w',pady=(6,0))
        ttk.Entry(side,textvariable=self.notes).pack(fill='x')
        ttk.Label(side,text='Leave geometry unverified unless checked. A partial image may be reviewed with hidden/uncertain landmarks. Never guess an off-screen point.',wraplength=305).pack(anchor='w',pady=8)
        self.diagram = tk.Canvas(side,width=300,height=140,background='#faf6ed',highlightthickness=0)
        self.diagram.pack(fill='x',pady=4)
        self.draw_template()
        ttk.Label(side,text='A/B = canonical court-left; C/D = court-right. This is NOT necessarily screen-left/right. Label one basket/end of the court per image.',wraplength=305).pack(anchor='w')
        ttk.Label(root,textvariable=self.status,padding=8,wraplength=1300).pack(fill='x')
        self.canvas.bind('<Configure>',self.configure_canvas)
        self.canvas.bind('<Button-1>',self.click)
        self.canvas.bind('<MouseWheel>',self.wheel)
        self.canvas.bind('<Button-4>',lambda e:self.zoom_at(1.2,e.x,e.y))
        self.canvas.bind('<Button-5>',lambda e:self.zoom_at(1/1.2,e.x,e.y))
        for button in (2,3):
            self.canvas.bind(f'<ButtonPress-{button}>',self.pan_start)
            self.canvas.bind(f'<B{button}-Motion>',self.pan_move)
        root.bind('<Control-s>',lambda e:self.save())
        root.bind('<Control-z>',lambda e:self.undo())
        root.bind('<KeyPress>',self.key)
        root.protocol('WM_DELETE_WINDOW',self.close)
        self.index = 0
        session = dataset.root/'session.json'
        if session.exists():
            value = read_json(session).get('image_id')
            self.index = next((i for i,r in enumerate(dataset.entries) if r['image_id']==value),0)
        self.load_current()

    def draw_template(self):
        d = self.diagram
        d.create_text(150,12,text='CourtVision template (metres)')
        d.create_rectangle(75,35,225,110,outline='#333',width=2)
        for key,x,y in [('A',75,110),('B',75,35),('C',225,35),('D',225,110)]:
            d.create_text(x+(-17 if x==75 else 17),y,text=key,fill='#0055aa',font=('Segoe UI',11,'bold'))
        d.create_text(150,126,text='baseline y = 0')
        d.create_text(150,48,text='free-throw y = 5.8')
        d.create_oval(143,83,157,97,outline='#777')

    def error(self, exc):
        self.status.set(str(exc))
        messagebox.showerror('Annotation not saved',str(exc),parent=self.root)

    def form_to_document(self):
        self.editor.document.update(review_status='reviewed' if self.reviewed.get() else 'draft',
            geometry_review=self.geometry.get(),geometry_note=self.geometry_note.get(),notes=self.notes.get())

    def load_current(self):
        entry = self.dataset.entries[self.index]
        self.image = self.dataset.load_image(entry)
        self.editor = AnnotationEditor(self.dataset,entry)
        document = self.editor.document
        self.reviewed.set(document['review_status']=='reviewed')
        self.geometry.set(document['geometry_review'])
        self.notes.set(document.get('notes',''))
        self.geometry_note.set(document.get('geometry_note',''))
        source = entry['source']
        self.metadata.set(f"{self.index+1}/{len(self.dataset.entries)} | {source.get('video',source.get('path',entry['file']))} | "
            f"frame {source.get('frame_index','—')} | native {entry['width']}×{entry['height']} | court group: {entry['court_group']} | "
            f"declared standard: {entry['court_standard']}")
        self.selection.set(self.dataset.schema['landmarks'][0]['id'])
        self.first_draw = True
        self.refresh()
        write_json(self.dataset.root/'session.json',dict(image_id=entry['image_id']))
        self.root.after_idle(self.fit)
        self.status.set('Point edits autosave a recoverable draft. Save creates editable JSON + preview PNG. Imported points still need review.')

    def refresh(self):
        self.table.delete(*self.table.get_children())
        for row in self.editor.document['landmarks']:
            text = '—' if row['xy'] is None else f"{row['xy'][0]:.1f}, {row['xy'][1]:.1f}"
            self.table.insert('', 'end',iid=row['id'],text=row['id'],values=(row['state'],text))
        self.table.selection_set(self.selection.get())
        self.update_definition()
        self.render()

    def update_definition(self):
        row = next(r for r in self.dataset.schema['landmarks'] if r['id']==self.selection.get())
        self.definition.set(f"{row['id']}: {row['name']}\nTemplate coordinate: {row['court_xy']} m")

    def select_from_table(self, event=None):
        selected = self.table.selection()
        if selected:
            self.selection.set(selected[0])
            self.update_definition()
            self.render()

    def configure_canvas(self, event=None):
        if not hasattr(self,'image'):
            return
        if self.first_draw:
            self.fit()
        else:
            self.render()

    def fit(self):
        w,h = self.canvas.winfo_width(),self.canvas.winfo_height()
        if w < 5 or h < 5:
            return
        self.viewport.fit(self.image.shape[1],self.image.shape[0],w,h)
        self.first_draw = False
        self.render()

    def render(self):
        if not hasattr(self,'image'):
            return
        w,h = max(1,self.canvas.winfo_width()),max(1,self.canvas.winfo_height())
        v = self.viewport
        # Render only the viewport, not a potentially enormous full zoomed image.
        matrix = np.float32([[v.scale,0,v.offset_x],[0,v.scale,v.offset_y]])
        view = cv2.warpAffine(self.image,matrix,(w,h),flags=cv2.INTER_LINEAR,borderValue=(43,37,32))
        self.photo = tk.PhotoImage(data=base64.b64encode(cv2.imencode('.png',view)[1].tobytes()).decode())
        self.canvas.itemconfigure(self.image_item,image=self.photo)
        self.canvas.delete('point')
        for row in self.editor.document['landmarks']:
            if row['xy'] is None:
                continue
            x,y = v.to_screen(*row['xy'])
            color = '#46ff70' if row['state']=='visible' else '#ffbb33'
            radius = 7 if row['id']==self.selection.get() else 5
            self.canvas.create_oval(x-radius,y-radius,x+radius,y+radius,outline=color,width=2,tags='point')
            text = f"{row['id']}  ({row['xy'][0]:.1f}, {row['xy'][1]:.1f})"
            self.canvas.create_text(x+9,y-12,text=text,anchor='sw',fill='black',font=('Segoe UI',10,'bold'),tags='point')
            self.canvas.create_text(x+8,y-13,text=text,anchor='sw',fill=color,font=('Segoe UI',10,'bold'),tags='point')

    def click(self,event):
        point = self.viewport.to_image(event.x,event.y)
        try:
            self.editor.set_point(self.selection.get(),self.click_state.get(),[round(v,4) for v in point])
            self.reviewed.set(False)
            self.refresh()
            self.status.set(f'{self.selection.get()} set at native pixels {point[0]:.2f}, {point[1]:.2f}. Draft saved.')
        except ValueError as exc:
            self.status.set(str(exc))

    def mark(self,state):
        row = next(r for r in self.editor.document['landmarks'] if r['id']==self.selection.get())
        point = row['xy'] if state in ('visible','uncertain') else None
        if state == 'visible':
            self.click_state.set('visible')
        if state == 'visible' and point is None:
            self.status.set('Click an observed location to mark this point visible.')
            return
        self.editor.set_point(self.selection.get(),state,point)
        if state == 'uncertain':
            self.click_state.set('uncertain')
        self.reviewed.set(False)
        self.refresh()
        self.status.set(f'{self.selection.get()}: {state}. Draft saved; no hidden location was invented.')

    def undo(self):
        self.editor.undo()
        self.reviewed.set(self.editor.document['review_status']=='reviewed')
        self.refresh()
        self.status.set('Undid the last point/reset action; draft saved.')

    def reset(self):
        self.editor.reset()
        self.reviewed.set(False)
        self.refresh()
        self.status.set('All points reset to unlabeled. Ctrl+Z restores them.')

    def save(self):
        try:
            self.form_to_document()
            self.editor.token = self.dataset.save(self.editor.entry,self.editor.document,self.editor.token)
            warnings = geometry_warnings(self.editor.document)
            self.status.set(f"Saved {self.editor.entry['image_id']}.json and preview PNG. "+' '.join(warnings))
            return True
        except (ValueError,OSError) as exc:
            self.error(exc)
            return False

    def keep_draft(self):
        self.form_to_document()
        # An incomplete review checkbox should not prevent recoverable work.
        self.editor.document['review_status'] = 'draft' if any(r['state']=='unlabeled' for r in self.editor.document['landmarks']) else self.editor.document['review_status']
        self.dataset.draft(self.editor.entry,self.editor.document)

    def navigate(self, delta):
        index = self.index+delta
        if 0 <= index < len(self.dataset.entries):
            try:
                self.keep_draft()
                self.index = index
                self.load_current()
            except (ValueError,OSError) as exc:
                self.error(exc)

    def zoom_at(self, factor, x, y):
        self.viewport.zoom(factor,x,y)
        self.render()

    def zoom_center(self, factor):
        self.zoom_at(factor,self.canvas.winfo_width()/2,self.canvas.winfo_height()/2)

    def wheel(self,event):
        self.zoom_at(1.2 if event.delta>0 else 1/1.2,event.x,event.y)

    def pan_start(self,event):
        self.pan_origin = (event.x,event.y)

    def pan_move(self,event):
        if self.pan_origin:
            self.viewport.offset_x += event.x-self.pan_origin[0]
            self.viewport.offset_y += event.y-self.pan_origin[1]
            self.pan_origin = (event.x,event.y)
            self.render()

    def key(self,event):
        if isinstance(self.root.focus_get(),(ttk.Entry,ttk.Combobox,tk.Entry,tk.Text)) or event.state & 4:
            return
        key = event.keysym.upper()
        ids = [r['id'] for r in self.dataset.schema['landmarks']]
        if key in ids:
            self.selection.set(key)
            self.table.selection_set(key)
        elif key == 'RIGHT': self.navigate(1)
        elif key == 'LEFT': self.navigate(-1)
        elif key == 'F': self.fit()
        elif key == 'H': self.mark('not_visible')
        elif key == 'U': self.mark('uncertain')
        elif key == 'V': self.mark('visible')

    def close(self):
        try:
            self.keep_draft()
            self.root.destroy()
        except (ValueError,OSError) as exc:
            self.error(exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',default='data/court_landmarks')
    parser.add_argument('--image',help='Import a copy of an existing image, then annotate it.')
    parser.add_argument('--court-group',default='unverified_import_collection')
    args = parser.parse_args()
    dataset = Dataset(args.dataset)
    if args.image:
        path = project_path(args.image)
        entry = dataset.add_image(read_image(path),dict(kind='photo',path=str(path),sha256=digest_file(path),
            license='unknown; verify source rights',source_url=None),args.court_group)
        write_json(dataset.root/'session.json',dict(image_id=entry['image_id']))
    root = tk.Tk()
    try:
        LandmarkApp(root,dataset)
        root.mainloop()
    except (ValueError,OSError) as exc:
        root.destroy()
        raise SystemExit(str(exc)) from exc


if __name__ == '__main__':
    main()
