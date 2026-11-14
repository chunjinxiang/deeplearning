"""Standalone Tk desktop annotator. Stores only v2 JSON, drafts and previews."""
from copy import deepcopy
import base64
import re
import tkinter as tk
from tkinter import ttk,messagebox,filedialog,simpledialog
import uuid
import cv2
import numpy as np
from .core import (ROOT,DATA,FEATURES,STATES,CONVENTION,Editor,empty_annotation,
                   read_json,write_json,read_image,save_png,validate,digest,template)
from .suggestions import edge_segments
from .workflow_policy import annotation_entries
from .half_court import (MODES,LAYOUTS,STATE_HELP,ORIENTATION_HELP,view_settings,
    feature_groups,feature_help,side_swap_candidate,backup_before_correction)

class Viewport:
    def __init__(self):self.scale=1.;self.offset=np.zeros(2)
    def native(self,x,y):return (np.array([x,y])-self.offset)/self.scale
    def screen(self,p):return np.array(p)*self.scale+self.offset
    def zoom(self,factor,x,y):
        p=self.native(x,y);self.scale=float(np.clip(self.scale*factor,.025,16.))
        self.offset=np.array([x,y])-p*self.scale
    def fit(self,w,h,cw,ch):
        self.scale=min(max(cw,1)/w,max(ch,1)/h)*.95
        self.offset=(np.array([cw,ch])-np.array([w,h])*self.scale)/2

class GeometryApp:
    def __init__(self,root,manifest):
        self.root=root;self.manifest=read_json(manifest);self.entries=annotation_entries(self.manifest)
        if not self.entries:raise ValueError('Empty worklist; run the v2 preparation script first.')
        for entry in self.entries:
            if not re.fullmatch(r'[A-Za-z0-9_-]+',entry['image_id']):raise ValueError('Unsafe image ID.')
        self.index=0;self.viewport=Viewport();self.buffer=[];self.photo=None;self.dirty=False
        self.status=tk.StringVar(value='Left click: point / vertex. Enter: finish polyline. Right drag: pan. Wheel: zoom.')
        self.selected=tk.StringVar(value=next(iter(FEATURES)));self.state=tk.StringVar(value='visible')
        self.reviewer=tk.StringVar();self.review=tk.StringVar(value='draft')
        self.end=tk.StringVar(value='unknown');self.end_anchor=tk.StringVar();self.side_anchor=tk.StringVar()
        self.orientation=tk.BooleanVar();self.standard=tk.StringVar(value='unknown');self.dim_status=tk.StringVar(value='unverified')
        self.dim_evidence=tk.StringVar();self.convention=tk.BooleanVar();self.info=tk.StringVar()
        self.mode=tk.StringVar(value=MODES['single_basket']);self.basket=tk.StringVar(value='end_0')
        self.venue=tk.StringVar(value='unknown');self.venue_evidence=tk.StringVar()
        root.title('CourtVision v2 — Court Geometry Annotation')
        root.geometry(f'{min(1400,root.winfo_screenwidth()-60)}x{min(900,root.winfo_screenheight()-80)}')
        root.minsize(min(980,root.winfo_screenwidth()-60),min(680,root.winfo_screenheight()-80))
        toolbar=ttk.Frame(root,padding=5);toolbar.pack(fill='x')
        for label,fn in [('Previous',lambda:self.navigate(-1)),('Next',lambda:self.navigate(1)),('Save',self.save),
                         ('Undo',self.undo),('Delete feature',self.delete),('Fit',self.fit),('Finish line',self.finish),('Edge suggestions',self.edges)]:
            ttk.Button(toolbar,text=label,command=fn).pack(side='left',padx=2)
        ttk.Label(root,textvariable=self.info,wraplength=1300,padding=5).pack(fill='x')
        main=ttk.Frame(root);main.pack(fill='both',expand=True)
        self.canvas=tk.Canvas(main,bg='#20252b',highlightthickness=0);self.canvas.pack(side='left',fill='both',expand=True)
        panel=tk.Canvas(main,width=405,highlightthickness=0);panel.pack(side='left',fill='y')
        scrollbar=ttk.Scrollbar(main,orient='vertical',command=panel.yview);scrollbar.pack(side='right',fill='y')
        panel.configure(yscrollcommand=scrollbar.set)
        side=ttk.Frame(panel,padding=8);window=panel.create_window(0,0,window=side,anchor='nw')
        side.bind('<Configure>',lambda e:panel.configure(scrollregion=panel.bbox('all')))
        panel.bind('<Configure>',lambda e:panel.itemconfigure(window,width=e.width))
        self.combo(side,'Annotation mode',self.mode,tuple(MODES.values()))
        self.combo(side,'Show features at this physical basket end',self.basket,('end_0','end_1'))
        self.combo(side,'Physical venue (independent of camera framing)',self.venue,LAYOUTS)
        self.entry(side,'Layout evidence (leave unknown if not established)',self.venue_evidence)
        ttk.Label(side,text='Venue axes, not screen left/right',font=('Segoe UI',11,'bold')).pack(anchor='w')
        ttk.Label(side,text='Before clicking: choose permanent venue anchors. Camera near/far is valid only for describing this frame. Leave orientation unconfirmed if unsure.',wraplength=370).pack(anchor='w',pady=4)
        ttk.Button(side,text='Read orientation instructions',command=lambda:messagebox.showinfo('Before annotation',ORIENTATION_HELP,parent=root)).pack(fill='x')
        self.diagram=tk.Canvas(side,width=370,height=140,bg='#f4f5ef');self.diagram.pack(fill='x')
        ttk.Label(side,text='Select a semantic feature, then draw on the image.',wraplength=360).pack(anchor='w')
        self.tree=ttk.Treeview(side,columns=('status','ok'),show='tree headings',height=12,selectmode='browse')
        self.tree.heading('#0',text='ID');self.tree.column('#0',width=220);self.tree.heading('status',text='State');self.tree.column('status',width=90)
        self.tree.heading('ok',text='✓');self.tree.column('ok',width=25);self.tree.pack(fill='x')
        self.tree.bind('<<TreeviewSelect>>',self.select)
        self.definition=tk.StringVar();ttk.Label(side,textvariable=self.definition,wraplength=360).pack(anchor='w',pady=5)
        self.combo(side,'Visibility / drawing state',self.state,STATES)
        self.state_help=tk.StringVar(value=STATE_HELP['visible'])
        self.state.trace_add('write',lambda *_:self.state_help.set(STATE_HELP.get(self.state.get(),'')))
        ttk.Label(side,textvariable=self.state_help,wraplength=370).pack(anchor='w')
        for text,fn in [('Apply state (absent clears coordinates)',self.apply_state),('Confirm selected feature',self.confirm)]:
            ttk.Button(side,text=text,command=fn).pack(fill='x',pady=2)
        ttk.Label(side,text='Suggestions are unverified; choose a feature ID yourself.',wraplength=360).pack(anchor='w',pady=5)
        self.suggest=tk.Listbox(side,height=4,exportselection=False);self.suggest.pack(fill='x')
        ttk.Button(side,text='Apply selected suggestion as DRAFT',command=self.apply_suggestion).pack(fill='x')
        self.combo(side,'Visible basket end (manual)',self.end,('unknown','end_0','end_1','both'))
        self.entry(side,'Physical end_0 anchor (e.g. building-facing basket)',self.end_anchor)
        self.entry(side,'Physical side_0 anchor (e.g. road-side sideline)',self.side_anchor)
        ttk.Checkbutton(side,text='I confirmed the venue orientation',variable=self.orientation,command=self.metadata_edit).pack(anchor='w')
        ttk.Button(side,text='Swap side IDs (preview + backup)',command=self.swap_sides).pack(fill='x',pady=3)
        ttk.Label(side,text='For a mistaken whole-venue side convention only. Exchanges both sides without losing labels; all affected confirmations are cleared. Do not use for one incorrect click.',wraplength=370).pack(anchor='w')
        self.combo(side,'Court standard',self.standard,('unknown','FIBA_2024','NBA_2025_26','custom'))
        ttk.Button(side,text='Load measured custom template JSON',command=self.load_custom_template).pack(fill='x')
        self.combo(side,'THIS court dimension evidence',self.dim_status,('unverified','verified'))
        self.entry(side,'Venue measurement / authoritative evidence',self.dim_evidence)
        ttk.Checkbutton(side,text='I reviewed the rule-datum marking edges',variable=self.convention,command=self.metadata_edit).pack(anchor='w')
        self.entry(side,'Reviewer name',self.reviewer)
        self.combo(side,'Document review (Save validates prerequisites)',self.review,('draft','reviewed','verified'),mark_edit=False)
        ttk.Label(side,text='Leave invisible features unannotated or mark a specific absence reason. Do not guess coordinates. A reviewed label is not proof of physical dimensions.',wraplength=360).pack(anchor='w',pady=8)
        ttk.Label(root,textvariable=self.status,wraplength=1350,padding=6).pack(fill='x')
        self.canvas.bind('<Configure>',lambda e:self.render())
        self.canvas.bind('<Button-1>',self.click);self.canvas.bind('<MouseWheel>',self.wheel)
        self.canvas.bind('<ButtonPress-3>',lambda e:setattr(self,'pan',(e.x,e.y)))
        self.canvas.bind('<B3-Motion>',self.pan_move)
        root.bind('<Control-s>',lambda e:self.save());root.bind('<Control-z>',lambda e:self.undo())
        self.canvas.bind('<Return>',lambda e:self.finish());self.canvas.bind('<Escape>',lambda e:self.cancel_buffer())
        root.protocol('WM_DELETE_WINDOW',self.close)
        session=DATA/'session.json'
        if session.exists():
            image_id=read_json(session).get('image_id');self.index=next((i for i,e in enumerate(self.entries) if e['image_id']==image_id),0)
        self.load();root.after_idle(self.fit)

    def entry(self,parent,label,variable):
        ttk.Label(parent,text=label,wraplength=360).pack(anchor='w');entry=ttk.Entry(parent,textvariable=variable);entry.pack(fill='x')
        def edited(event):
            if variable is self.end_anchor or variable is self.side_anchor:self.orientation.set(False)
            self.metadata_edit()
        entry.bind('<KeyRelease>',edited)
    def combo(self,parent,label,variable,values,mark_edit=True):
        ttk.Label(parent,text=label,wraplength=360).pack(anchor='w');box=ttk.Combobox(parent,textvariable=variable,values=values,state='readonly');box.pack(fill='x')
        if mark_edit:
            def edited(event):
                if variable is self.end:self.orientation.set(False)
                self.metadata_edit()
            box.bind('<<ComboboxSelected>>',edited)
        else:box.bind('<<ComboboxSelected>>',lambda e:setattr(self,'dirty',True))
    def alert(self,exc):self.status.set(str(exc));messagebox.showerror('CourtVision v2',str(exc),parent=self.root)
    def metadata_edit(self):
        if hasattr(self,'editor'):
            self.review.set('draft');self.dirty=True
            if hasattr(self,'tree'):
                current=(self.mode.get(),self.basket.get())
                if current!=getattr(self,'displayed_scope',None):self.cancel_buffer();self.refresh()
    def from_document(self):
        doc=self.editor.document;o=doc['orientation'];c=doc['court']
        self.custom_dimensions=c.get('dimensions_m') if c['standard']=='custom' else None
        view=view_settings(doc);venue=doc.get('venue',dict(layout='unknown',evidence=''))
        self.mode.set(MODES[view['mode']]);self.basket.set(view['selected_end'])
        self.venue.set(venue['layout']);self.venue_evidence.set(venue.get('evidence',''))
        for var,value in [(self.review,doc['review_status']),(self.reviewer,doc['reviewer']),(self.end,o['visible_end']),
            (self.end_anchor,o['end_0_anchor']),(self.side_anchor,o['side_0_anchor']),(self.orientation,o['confirmed']),
            (self.standard,c['standard']),(self.dim_status,c['dimensions_status']),(self.dim_evidence,c['evidence']),
            (self.convention,doc['marking_convention']==CONVENTION)]:var.set(value)
    def to_document(self):
        d=self.editor.document;d.update(review_status=self.review.get(),reviewer=self.reviewer.get().strip(),marking_convention=CONVENTION if self.convention.get() else 'unknown')
        d['orientation']=dict(visible_end=self.end.get(),end_0_anchor=self.end_anchor.get().strip(),side_0_anchor=self.side_anchor.get().strip(),confirmed=self.orientation.get())
        dimensions=self.custom_dimensions if self.standard.get()=='custom' else template(self.standard.get())['dimensions_m']
        d['court']=dict(standard=self.standard.get(),dimensions_status=self.dim_status.get(),evidence=self.dim_evidence.get().strip(),dimensions_m=dimensions)
        d['view']=dict(mode=self.mode_id(),selected_end=self.basket.get())
        d['venue']=dict(layout=self.venue.get(),evidence=self.venue_evidence.get().strip())
    def mode_id(self):return next(k for k,v in MODES.items() if v==self.mode.get())
    def check_disk_versions(self):
        if (digest(self.label) if self.label.exists() else None)!=self.token:
            raise ValueError('Another session changed this label; reopen before saving/correcting.')
        if (digest(self.draft) if self.draft.exists() else None)!=self.draft_token:
            raise ValueError('Another session changed this draft; reopen before saving/correcting.')
    def write_draft(self):
        self.check_disk_versions()
        write_json(self.draft,dict(base_sha256=self.token,document=self.editor.document))
        self.draft_token=digest(self.draft)
    def swap_sides(self):
        try:
            if self.buffer:raise ValueError('Finish or cancel drawing first.')
            self.check_disk_versions();self.to_document()
            candidate=side_swap_candidate(self.editor.document,end_0_anchor=self.end_anchor.get(),side_0_anchor=self.side_anchor.get())
            moves=[f'{k} -> {k[:-1]}'+('1' if k.endswith('0') else '0')
                   for k,f in self.editor.document['features'].items()
                   if k.endswith(('.side_0','.side_1')) and f['state']!='unannotated']
            if not moves:raise ValueError('There are no side-qualified annotations to swap.')
            prompt=('Use this only after you confirm that the OLD side convention is reversed.\n'
                    'Both complete feature records are exchanged; coordinates are unchanged.\n'
                    'New side_0 anchor: '+self.side_anchor.get()+'\n\n'+'\n'.join(moves)+
                    '\n\nCreate backups and apply as an UNREVIEWED draft? Orientation remains unconfirmed.')
            if not messagebox.askyesno('Review the physical side-ID correction',prompt,parent=self.root):return
            self.check_disk_versions()
            backup=backup_before_correction(self.editor.document,[self.label,self.draft],DATA/'history')
            self.editor.history.append(deepcopy(self.editor.document));self.editor.document=candidate
            self.from_document();self.changed();self.status.set('Side IDs swapped in draft; review each affected feature. Backup: '+str(backup))
        except (ValueError,OSError) as exc:self.alert(exc)
    def load_custom_template(self):
        filename=filedialog.askopenfilename(parent=self.root,filetypes=[('Court template JSON','*.json')])
        if not filename:return
        try:
            t=read_json(filename)
            if t['template_id']!='custom' or t!=template('custom',dimensions=t['dimensions_m'],evidence=t['evidence']):
                raise ValueError('Invalid custom geometry; create it with template("custom", dimensions=..., evidence=...).')
            self.custom_dimensions=t['dimensions_m'];self.standard.set('custom');self.dim_evidence.set(t['evidence']);self.dim_status.set('unverified');self.metadata_edit()
        except (ValueError,KeyError) as exc:self.alert(exc)
    def load(self):
        entry=self.entries[self.index];self.image=read_image(entry['path'])
        if self.image.shape[:2]!=(entry['height'],entry['width']) or digest(entry['path'])!=entry['sha256']:raise ValueError('Source image identity changed.')
        self.label=DATA/'annotations'/f"{entry['image_id']}.json";self.draft=DATA/'drafts'/f"{entry['image_id']}.json"
        self.token=digest(self.label) if self.label.exists() else None
        self.draft_token=digest(self.draft) if self.draft.exists() else None
        doc=read_json(self.label) if self.label.exists() else empty_annotation(entry)
        if self.draft.exists():
            draft=read_json(self.draft)
            if draft.get('base_sha256')==self.token:doc=draft['document']
        if doc['image']!=entry:raise ValueError('Worklist provenance differs from saved label.')
        validate(doc);self.editor=Editor(doc);self.from_document();self.buffer=[];self.dirty=False
        proposal=DATA/'suggestions'/f"{entry['image_id']}.json"
        payload=read_json(proposal) if proposal.exists() else None
        if payload and payload['image_sha256']!=entry['sha256']:raise ValueError('Stale suggestions belong to another image.')
        self.proposals=payload['suggestions'] if payload else [];self.refresh_suggestions()
        self.info.set(f"{self.index+1}/{len(self.entries)} | {entry['path']} | {entry['width']}×{entry['height']} | court: {entry['court_id']} | recording: {entry['recording_id']}")
        self.refresh();write_json(DATA/'session.json',dict(image_id=entry['image_id']));self.root.after_idle(self.fit)
    def refresh_suggestions(self):
        self.suggest.delete(0,'end')
        for i,s in enumerate(self.proposals):self.suggest.insert('end',f"{i+1}: {s['kind']} — {s.get('description',s['origin'])}")
    def refresh(self):
        opened={g:self.tree.item('group:'+g,'open') for g in feature_groups() if self.tree.exists('group:'+g)}
        self.tree.delete(*self.tree.get_children())
        self.displayed_scope=(self.mode.get(),self.basket.get())
        groups=feature_groups(self.mode_id(),self.basket.get());self.shown_keys={k for keys in groups.values() for k in keys}
        for group,keys in groups.items():
            parent='group:'+group;self.tree.insert('','end',iid=parent,text=group,open=opened.get(group,group!='Optional Context'))
            for k in keys:
                v=self.editor.document['features'][k]
                self.tree.insert(parent,'end',iid=k,text=k,values=(v['state'],'yes' if v['confirmed'] else ''))
        if self.selected.get() not in self.shown_keys:self.selected.set(next(iter(groups['Points'])))
        self.draw_diagram()
        self.tree.selection_set(self.selected.get());self.update_definition();self.render()
    def draw_diagram(self):
        d=self.diagram;d.delete('all');d.create_rectangle(85,28,280,112,outline='#273d50',width=2)
        d.create_text(180,14,text='side_1 (fixed venue side)');d.create_text(180,128,text='side_0 (fixed venue side)')
        end=self.basket.get()
        if self.mode_id()=='full_court':
            d.create_text(45,70,text='end_0')
            d.create_line(182,28,182,112,fill='#273d50');d.create_text(320,70,text='end_1')
        else:
            at_start=end=='end_0';d.create_text(45 if at_start else 320,70,text=end)
            d.create_rectangle(85 if at_start else 210,48,155 if at_start else 280,92,outline='#273d50')
            d.create_text(220 if at_start else 145,70,text='selected end\nreference view')
        d.create_text(180,100,text='Diagram is NOT camera orientation',font=('Segoe UI',8))
    def select(self,event=None):
        selection=self.tree.selection()
        if selection and selection[0] in FEATURES:
            if self.buffer and selection[0]!=self.selected.get():self.cancel_buffer()
            self.selected.set(selection[0]);self.update_definition();self.render()
    def update_definition(self):
        d=FEATURES[self.selected.get()]
        self.definition.set(f"{self.selected.get()}: {d['kind']}\n"+feature_help(self.selected.get()))
    def fit(self):
        if not hasattr(self,'image'):return
        h,w=self.image.shape[:2];self.viewport.fit(w,h,self.canvas.winfo_width(),self.canvas.winfo_height());self.render()
    def wheel(self,event):self.viewport.zoom(1.2 if event.delta>0 else 1/1.2,event.x,event.y);self.render()
    def pan_move(self,event):
        if not hasattr(self,'pan'):return
        self.viewport.offset+=np.array([event.x-self.pan[0],event.y-self.pan[1]]);self.pan=(event.x,event.y);self.render()
    def render(self):
        if not hasattr(self,'image') or not hasattr(self,'editor'):return
        w,h=max(1,self.canvas.winfo_width()),max(1,self.canvas.winfo_height());v=self.viewport
        matrix=np.array([[v.scale,0,v.offset[0]],[0,v.scale,v.offset[1]]])
        display=cv2.warpAffine(self.image,matrix,(w,h),flags=cv2.INTER_LINEAR,borderValue=(32,37,43))
        ok,encoded=cv2.imencode('.png',display)
        self.photo=tk.PhotoImage(data=base64.b64encode(encoded.tobytes()).decode())
        self.canvas.delete('all');self.canvas.create_image(0,0,anchor='nw',image=self.photo)
        for key,f in self.editor.document['features'].items():
            if key not in getattr(self,'shown_keys',FEATURES):continue
            pixels=f['pixels']
            if not pixels:continue
            color='#53ed91' if f['confirmed'] else '#ffc356'
            points=[v.screen(p) for p in pixels]
            if len(points)>1:self.canvas.create_line(*np.array(points).ravel(),fill=color,width=2)
            for x,y in points:self.canvas.create_oval(x-4,y-4,x+4,y+4,outline=color,width=2)
            x,y=points[0];self.canvas.create_text(x+7,y-12,text=key,fill=color,anchor='w',font=('Segoe UI',9,'bold'))
        for p in self.buffer:
            x,y=v.screen(p);self.canvas.create_oval(x-4,y-4,x+4,y+4,fill='#ee88ff')
    def changed(self):
        self.review.set('draft');self.dirty=True;self.to_document()
        try:
            validate(self.editor.document)
            self.write_draft()
        except ValueError as exc:self.status.set('Unsaved draft: '+str(exc))
        self.refresh()
    def click(self,event):
        self.canvas.focus_set();xy=self.viewport.native(event.x,event.y);h,w=self.image.shape[:2]
        if not(0<=xy[0]<w and 0<=xy[1]<h):return
        if self.state.get() not in ('visible','uncertain'):
            self.status.set('Choose visible/uncertain before placing coordinates, or use Apply state.');return
        key=self.selected.get();kind=FEATURES[key]['kind']
        if kind=='point':self.editor.change(key,[xy.tolist()],self.state.get());self.changed()
        else:
            self.buffer.append(xy.tolist());self.render()
            if kind=='segment' and len(self.buffer)==2:self.finish()
            else:self.status.set(f'{len(self.buffer)} vertices: Enter finishes; Escape cancels.')
    def finish(self):
        if not self.buffer:return
        try:self.editor.change(self.selected.get(),self.buffer,self.state.get());self.buffer=[];self.changed()
        except ValueError as exc:self.alert(exc)
    def cancel_buffer(self):self.buffer=[];self.render()
    def apply_state(self):
        key=self.selected.get();state=self.state.get();pixels=self.editor.document['features'][key]['pixels'] if state in ('visible','uncertain') else []
        reason=''
        if state=='not_applicable':
            reason=simpledialog.askstring('Physical absence evidence','Why does this feature physically not exist? Being outside the frame is not sufficient.',parent=self.root)
            if not reason:return
        try:
            self.to_document();self.editor.change(key,pixels,state,reason=reason);self.changed()
        except ValueError as exc:self.alert(exc)
    def delete(self):self.buffer=[];self.editor.change(self.selected.get(),[],'unannotated');self.changed()
    def undo(self):
        if self.buffer:self.buffer.pop();self.render();return
        self.editor.undo();self.from_document();self.dirty=True;self.changed()
    def confirm(self):
        try:self.editor.confirm(self.selected.get());self.changed()
        except ValueError as exc:self.alert(exc)
    def edges(self):
        self.proposals+=edge_segments(self.image);self.refresh_suggestions();self.status.set('Edges are proposals only. Assign an ID manually, inspect, then confirm.')
    def apply_suggestion(self):
        selection=self.suggest.curselection()
        if not selection:return
        item=self.proposals[selection[0]];key=self.selected.get()
        if item['kind']!=FEATURES[key]['kind']:self.alert('Select a feature with the same geometry type.');return
        try:self.editor.change(key,item['pixels'],item['state'],item['origin']);self.changed()
        except ValueError as exc:self.alert(exc)
    def save(self):
        try:
            if self.buffer:raise ValueError('Finish or cancel the current line before saving.')
            self.to_document();validate(self.editor.document,check_image=True)
            self.check_disk_versions()
            if self.label.exists():write_json(DATA/'history'/f'{self.label.stem}_{uuid.uuid4().hex}.json',read_json(self.label))
            write_json(self.label,self.editor.document);self.token=digest(self.label)
            preview=self.image.copy()
            for key,f in self.editor.document['features'].items():
                if key not in self.shown_keys:continue
                if not f['pixels']:continue
                p=np.round(f['pixels']).astype(np.int32);color=(60,235,100) if f['confirmed'] else (40,180,255)
                if len(p)>1:cv2.polylines(preview,[p],False,color,max(1,preview.shape[1]//800))
                for x,y in p:cv2.circle(preview,(int(x),int(y)),max(4,preview.shape[1]//250),color,2)
                cv2.putText(preview,key,tuple(p[0]),cv2.FONT_HERSHEY_SIMPLEX,max(.4,preview.shape[1]/3000),color,2)
            save_png(DATA/'previews'/f'{self.label.stem}.png',preview)
            write_json(self.draft,dict(base_sha256=self.token,document=self.editor.document))
            self.draft_token=digest(self.draft)
            display_path=self.label.relative_to(ROOT) if self.label.is_relative_to(ROOT) else self.label
            self.dirty=False;self.status.set('Saved '+str(display_path));return True
        except (ValueError,OSError) as exc:self.alert(exc);return False
    def can_leave(self):
        if not self.dirty and not self.buffer:return True
        answer=messagebox.askyesnocancel('Unsaved changes','Save before continuing?',parent=self.root)
        if answer is None:return False
        if answer:return self.save()
        # Explicit discard also discards the recoverable draft of this session.
        try:self.check_disk_versions()
        except ValueError as exc:self.alert(exc);return False
        if self.draft.exists():self.draft.unlink()
        return True
    def navigate(self,delta):
        if self.can_leave():self.index=(self.index+delta)%len(self.entries);self.load()
    def close(self):
        if self.can_leave():self.root.destroy()
