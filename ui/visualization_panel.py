"""Embedded histogram and spectrum presentation panels."""
from tkinter import ttk
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

class VisualizationPanel(ttk.LabelFrame):
 def __init__(self,parent):
  super().__init__(parent,text="Visualization",padding=6); self.figure=Figure(figsize=(6,2.2),dpi=80); self.axis=self.figure.add_subplot(111); self.canvas=FigureCanvasTkAgg(self.figure,master=self); self.canvas.get_tk_widget().pack(fill="both",expand=True); self.mode="empty"; self.clear()
 def clear(self):
  self.axis.clear(); self.axis.set_axis_off(); self.axis.text(.5,.5,"No visualization data",ha="center",va="center",transform=self.axis.transAxes); self.mode="empty"; self.canvas.draw_idle()
 def show_histogram(self,counts):
  values=np.asarray(counts)
  if values.shape!=(256,) or values.dtype.kind not in "iu" or np.any(values<0): raise ValueError("Histogram requires 256 nonnegative integer bins.")
  self.axis.clear(); self.axis.set_axis_on(); self.axis.bar(np.arange(256),values,width=1,color="#2563eb"); self.axis.set(xlim=(0,255),xlabel="Pixel Intensity",ylabel="Pixel Count",title="Histogram"); self.mode="histogram"; self.canvas.draw_idle()
 def show_spectrum(self,display):
  values=np.asarray(display)
  if values.ndim!=2 or not values.size or values.dtype.kind not in "iuf" or not np.all(np.isfinite(values)): raise ValueError("Spectrum requires a nonempty finite 2D numeric array.")
  self.axis.clear(); self.axis.set_axis_on(); self.axis.imshow(values,cmap="gray",origin="upper",aspect="auto"); self.axis.set(xlabel="Horizontal Frequency Index",ylabel="Vertical Frequency Index",title="Magnitude Spectrum"); self.mode="spectrum"; self.canvas.draw_idle()
 def close(self):
  self.figure.clear(); self.canvas.get_tk_widget().destroy()
