import tkinter as tk
import numpy as np
import pytest
from matplotlib.figure import Figure
from ui.controls import OPERATIONS
from ui.main_window import StudioApplication
from ui.visualization_panel import VisualizationPanel

@pytest.fixture(scope="module")
def app(new_tk_root):
 try: root=new_tk_root()
 except tk.TclError as exc: pytest.skip(str(exc))
 root.withdraw(); studio=StudioApplication(root); root.update_idletasks(); yield root,studio
 try:
  if root.winfo_exists(): studio.close()
 except tk.TclError: pass

def test_every_operation_defaults_and_dynamic_fields(app):
 root,studio=app; studio.state._original=np.zeros((2,2),np.uint8); studio.state._current=studio.state._original.copy(); studio._update_actions()
 seen=set()
 for panel in studio.operation_panels:
  for index,spec in enumerate(panel.specs):
   panel.selector.current(index); panel._switch(); root.update_idletasks(); request=panel.collect_request()
   assert request["operation"]==spec.key and set(request["parameters"])=={f.name for f in spec.fields}
   assert len(panel.fields)==len(spec.fields); seen.add((request["category"],request["operation"]))
 assert len(seen)==sum(map(len,OPERATIONS.values()))

def test_invalid_values_and_parameterless_operations(app):
 _,studio=app; point=studio.operation_panels[0]; point.selector.current(0); point._switch(); point.fields["amount"].value.set(""); assert point.submit() is None and "required" in point.message.get()
 point.fields["amount"].value.set("999"); assert point.submit() is None and "at most" in point.message.get()
 point.selector.current(2); point._switch(); assert point.collect_request()["parameters"]=={}
 spatial=studio.operation_panels[1]; spatial.selector.current(0); spatial._switch(); spatial.fields["size"].value.set("4"); assert spatial.submit() is None and "odd" in spatial.message.get()

def test_disabled_state_and_canonical_preservation(app):
 _,studio=app
 for panel in studio.operation_panels: panel.set_enabled(False)
 assert all(str(p.apply_button["state"])=="disabled" for p in studio.operation_panels)
 image=np.arange(12,dtype=np.uint8).reshape(3,4); studio.state._original=image.copy(); studio.state._current=image.copy(); studio._update_actions(); before=studio.state.current
 assert all(str(p.apply_button["state"])=="normal" for p in studio.operation_panels); studio.operation_panels[0].submit(); assert np.array_equal(studio.state.original,before)

def test_visualization_lifecycle_reuses_one_canvas(app):
 root,studio=app; panel=studio.visualization; widget=panel.canvas.get_tk_widget(); figure=panel.figure
 assert panel.mode=="empty" and isinstance(figure,Figure)
 counts=np.zeros(256,dtype=np.int64); counts[10]=5; panel.show_histogram(counts); root.update_idletasks(); assert panel.mode=="histogram" and panel.canvas.get_tk_widget() is widget
 panel.show_histogram(np.ones(256,dtype=np.int64)); panel.show_spectrum(np.arange(12,dtype=float).reshape(3,4)); root.geometry("1000x700"); root.update(); assert panel.mode=="spectrum" and panel.canvas.get_tk_widget() is widget
 panel.clear(); assert panel.mode=="empty" and panel.figure is figure
 with pytest.raises(ValueError): panel.show_histogram(np.zeros(2,dtype=int))
 with pytest.raises(ValueError): panel.show_spectrum(np.array([[np.nan]]))

def test_busy_state_restores_after_success_and_failure(app):
 _,studio=app; studio.run_controlled(lambda: None); assert str(studio.open_button["state"])=="normal" and "completed" in studio.status.get()
 with pytest.raises(RuntimeError): studio.run_controlled(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
 assert str(studio.open_button["state"])=="normal" and "boom" in studio.status.get()
 for _ in range(5): studio.run_controlled(lambda: None)

def test_standalone_panel_cleanup(app):
 root,_studio=app; panel=VisualizationPanel(root); panel.pack(); panel.show_spectrum(np.ones((2,2))); panel.close(); assert not panel.canvas.get_tk_widget().winfo_exists()
