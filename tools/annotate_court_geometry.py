"""Launch the isolated v2 annotator with optional, group-local Auto-next.

This GUI extension changes selection only. Shared annotation/calibration code
and the original image coordinates are unchanged.
"""
from pathlib import Path
import argparse
import sys
import tkinter as tk
from tkinter import ttk
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from courtvision.court_registration_v2.core import DATA,FEATURES,path,read_json,write_json
from courtvision.court_registration_v2 import gui as base_gui
from courtvision.court_registration_v2.half_court import feature_groups
from courtvision.court_registration_v2.workflow_policy import annotation_entries


class GeometryApp(base_gui.GeometryApp):
    """Keep the base editor intact; advance only after a completed manual edit."""
    def __init__(self,root,manifest):
        self.auto_next=tk.BooleanVar(master=root,value=True)
        self.next_status=tk.StringVar(master=root,value='Auto-next selects unannotated labels; review remains manual.')
        self.disabled_labels=set()
        self._undo_focus={}
        self._finished_key=None
        self._loading=False
        self._undoing=False
        self._last_change_saved=False
        super().__init__(root,manifest)
        bar=ttk.Frame(root,padding=(6,3))
        bar.pack(fill='x',before=self.canvas.master)
        self.auto_next_checkbox=ttk.Checkbutton(bar,text='Auto-next label',variable=self.auto_next,command=self.toggle_auto_next)
        self.auto_next_checkbox.pack(side='left')
        ttk.Label(bar,textvariable=self.next_status,wraplength=1000).pack(side='left',padx=12)

    def _disabled(self,key):
        feature=self.editor.document['features'][key]
        tags=self.tree.item(key,'tags') if self.tree.exists(key) else ()
        return (key in self.disabled_labels or feature.get('disabled',False)
                or feature.get('enabled',True) is False or 'disabled' in tags)

    def _store_session(self):
        if self._loading or not hasattr(self,'editor'):return
        session_path=base_gui.DATA/'session.json'
        session=read_json(session_path) if session_path.exists() else {}
        session.update(image_id=self.entries[self.index]['image_id'],auto_next_label=self.auto_next.get(),
                       selected_feature=self.selected.get(),finished_feature=self._finished_key)
        try:write_json(session_path,session)
        except OSError as exc:self.next_status.set('Selection preference not saved: '+str(exc))

    def load(self):
        session_path=base_gui.DATA/'session.json'
        session=read_json(session_path) if session_path.exists() else {}
        self._loading=True
        try:
            super().load()
            self._undo_focus.clear();self._finished_key=None
            pref=session.get('auto_next_label',True)
            self.auto_next.set(pref if isinstance(pref,bool) else True)
            if session.get('image_id')==self.entries[self.index]['image_id']:
                key=session.get('selected_feature')
                if key in self.shown_keys and not self._disabled(key):
                    self._choose(key)
                    if session.get('finished_feature')==key and self.editor.document['features'][key]['state']!='unannotated':
                        self._finished_key=key
            if self._finished_key and self.auto_next.get():
                self.next_status.set('No next unannotated label in this group. Select a label/group or turn off Auto-next to edit.')
            else:self.next_status.set('Next label: '+self.selected.get() if self.auto_next.get() else 'Auto-next off; select any label to edit.')
        finally:self._loading=False
        self._store_session()

    def _choose(self,key):
        """Reveal the selected row without changing focus away from the canvas."""
        self.selected.set(key)
        self.tree.selection_set(key);self.tree.focus(key);self.tree.see(key)
        state=self.editor.document['features'][key]['state']
        self.state.set('visible' if state=='unannotated' else state)
        self.update_definition();self.render()

    def select(self,event=None):
        before=self.selected.get()
        super().select(event)
        if self.selected.get()!=before:
            self._finished_key=None
            state=self.editor.document['features'][self.selected.get()]['state']
            self.state.set('visible' if state=='unannotated' else state)
            self.next_status.set('Next label: '+self.selected.get() if self.auto_next.get() else 'Auto-next off; selected: '+self.selected.get())
            self._store_session()

    def metadata_edit(self):
        old=getattr(self,'displayed_scope',None)
        super().metadata_edit()
        if old!=getattr(self,'displayed_scope',None):
            self._finished_key=None
            self.next_status.set('Next label: '+self.selected.get())
            self._store_session()

    def toggle_auto_next(self):
        self._finished_key=None
        self.next_status.set('Next label: '+self.selected.get() if self.auto_next.get() else 'Auto-next off; select an existing label to correct it.')
        self._store_session()

    def changed(self):
        if not self._undoing and self.editor.history:
            self._undo_focus.setdefault(id(self.editor.history[-1]),(self.selected.get(),self.state.get()))
        super().changed()
        # Base changed() reports write/validation errors in the status bar. Do
        # not advance and hide such an error; require the exact edit to be saved.
        try:
            saved=read_json(self.draft)
            self._last_change_saved=(saved.get('base_sha256')==self.token and saved.get('document')==self.editor.document)
        except (OSError,ValueError):self._last_change_saved=False

    def _advance(self,completed):
        if not self.auto_next.get():return
        if not self._last_change_saved:
            self.next_status.set('Auto-next paused: draft was not saved. Resolve the status-bar error first.');return
        # No wrap and no group change. Even in advanced full-schema mode,
        # automatic navigation stays inside the selected basket's half court.
        group=self.tree.parent(completed)
        relevant={k for keys in feature_groups('single_basket',self.basket.get()).values() for k in keys}
        siblings=list(self.tree.get_children(group)) if completed in relevant else []
        following=siblings[siblings.index(completed)+1:] if completed in siblings else []
        for key in following:
            if key not in relevant or key not in self.shown_keys or self._disabled(key):continue
            feature=self.editor.document['features'][key]
            if feature['confirmed'] or feature['state']!='unannotated' or feature['pixels']:continue
            self._finished_key=None;self._choose(key)
            self.next_status.set('Next label: '+key);self._store_session();return
        self._finished_key=completed
        self.next_status.set('No next unannotated label in this group. Select a label/group or turn off Auto-next to edit.')
        self._store_session()

    def click(self,event):
        key=self.selected.get()
        if self._disabled(key):self.next_status.set('This label is disabled; select another label.');return
        if self.auto_next.get() and self._finished_key==key:
            self.next_status.set('Group finished. Select another label or turn off Auto-next before editing this feature.');return
        count=len(self.editor.history)
        super().click(event)
        if FEATURES[key]['kind']=='point' and len(self.editor.history)>count:self._advance(key)
        # Segment completion calls our finish() from the base click handler.

    def finish(self):
        if not self.buffer:return
        key=self.selected.get()
        if len(self.buffer)<2:
            self.next_status.set('Add at least two vertices before finishing; Escape cancels.');return
        count=len(self.editor.history)
        super().finish()
        if not self.buffer and len(self.editor.history)>count:self._advance(key)

    def apply_state(self):
        key=self.selected.get();count=len(self.editor.history)
        super().apply_state()
        if len(self.editor.history)>count and self.editor.document['features'][key]['state']!='unannotated':self._advance(key)

    def delete(self):
        self._finished_key=None
        super().delete()
        self.next_status.set('Cleared '+self.selected.get()+'; selection retained.');self._store_session()

    def undo(self):
        if self.buffer:
            super().undo();return
        if not self.editor.history:
            self.next_status.set('Nothing to undo in this session.');return
        snapshot=self.editor.history[-1]
        focus=self._undo_focus.pop(id(snapshot),None)
        if focus is None:
            differing=[k for k in FEATURES if snapshot['features'][k]!=self.editor.document['features'][k]]
            focus=(differing[0] if differing else self.selected.get(),'visible')
        self._undoing=True
        try:
            self.editor.undo();self.from_document();self._finished_key=None
            self.selected.set(focus[0]);self.state.set(focus[1]);self.changed()
            self.tree.see(self.selected.get())
        finally:self._undoing=False
        self.next_status.set('Undo: '+self.selected.get()+'; ready to redraw.');self._store_session()

    def save(self):
        saved=super().save()
        if saved:self._store_session()
        return saved

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',default=str(DATA/'manifests/phase1_worklist.json'))
    args=parser.parse_args()
    if not path(args.manifest).exists():parser.error('Run tools/court_registration_v2/prepare_phase1.py first.')
    try:annotation_entries(read_json(args.manifest))
    except ValueError as exc:parser.error(str(exc))
    root=tk.Tk();GeometryApp(root,path(args.manifest));root.mainloop()

if __name__=='__main__':main()
