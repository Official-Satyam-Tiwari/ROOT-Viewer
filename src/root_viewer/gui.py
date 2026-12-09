"""Desktop GUI for browsing and plotting branches of ROOT files."""

from __future__ import annotations

import os
import threading
from tkinter import filedialog
from typing import Optional

import customtkinter as ctk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure

from . import __version__
from .core import (
    common_bins,
    histogram_errors,
    list_branches,
    list_trees,
    read_branch,
    read_branches,
)

SELECT_TREE = "Select tree..."
MODES = ["1D Hist", "2D Hist", "Scatter", "Overlaid Hist"]

PALETTE = {
    "bg": "#F3F4F6",
    "sidebar": "#FFFFFF",
    "accent": "#3B82F6",
    "accent_hover": "#2563EB",
    "text": "#1F2937",
    "text_dim": "#6B7280",
    "error": "#DC2626",
    "border": "#E5E7EB",
    "plot_bg": "#FFFFFF",
}
COLORS = {
    "Blue": "#3B82F6",
    "Green": "#10B981",
    "Red": "#EF4444",
    "Yellow": "#F59E0B",
    "Purple": "#8B5CF6",
    "Black": "#111827",
}
CMAPS = ["viridis", "plasma", "magma", "cividis", "Blues", "Greens", "Reds"]
MARKERS = {"Circle": "o", "Square": "s", "Triangle": "^", "Cross": "x", "Star": "*"}


class RootViewer(ctk.CTk):
    """Main application window."""

    def __init__(self, path: Optional[str] = None):
        ctk.set_appearance_mode("Light")
        ctk.set_default_color_theme("blue")
        super().__init__()

        self.title(f"ROOT Viewer {__version__}")
        self.geometry("1400x950")
        self.minsize(1000, 700)
        self.colors = PALETTE
        self.configure(fg_color=self.colors["bg"])
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.file_path = ""
        self.branches: list[str] = []
        self.is_loading = False
        self.params_visible = False
        self.cbar = None

        self._setup_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        if path:
            self.after(100, lambda: self.open_file(path))

    # ------------------------------------------------------------------ UI
    def _font(self, size: int, bold: bool = False):
        return ctk.CTkFont(size=size, weight="bold" if bold else "normal")

    def _section_label(self, parent, text):
        return ctk.CTkLabel(parent, text=text, font=self._font(16, True), text_color=self.colors["text"])

    def _combo(self, parent, **kw):
        return ctk.CTkComboBox(
            parent, values=["-"], font=self._font(15), dropdown_font=self._font(15),
            corner_radius=6, border_color=self.colors["border"], height=40, state="readonly", **kw,
        )

    def _slider(self, parent, label_fmt, lo, hi, steps, init):
        lbl = ctk.CTkLabel(parent, text=label_fmt(init), font=self._font(15), text_color=self.colors["text_dim"])
        sld = ctk.CTkSlider(parent, from_=lo, to=hi, number_of_steps=steps,
                            command=lambda v: lbl.configure(text=label_fmt(v)),
                            button_color=self.colors["accent"])
        sld.set(init)
        return lbl, sld

    def _check(self, parent, text):
        return ctk.CTkCheckBox(parent, text=text, font=self._font(15), checkbox_width=25, checkbox_height=25,
                               border_color=self.colors["border"], hover_color=self.colors["accent"])

    def _setup_ui(self):
        c = self.colors
        sidebar = ctk.CTkScrollableFrame(self, width=400, corner_radius=0, fg_color=c["sidebar"],
                                         border_width=1, border_color=c["border"])
        sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar = sidebar

        header = ctk.CTkFrame(sidebar, fg_color="transparent")
        header.pack(fill="x", pady=(30, 20), padx=20)
        ctk.CTkLabel(header, text="ROOT Viewer", font=self._font(32, True), text_color=c["text"]).pack(anchor="w")
        ctk.CTkLabel(header, text="Data Visualization", font=self._font(16), text_color=c["text_dim"]).pack(anchor="w")

        self.file_btn = ctk.CTkButton(sidebar, text="Load ROOT File", command=self.select_file,
                                      fg_color=c["accent"], hover_color=c["accent_hover"],
                                      font=self._font(18, True), height=50, corner_radius=8)
        self.file_btn.pack(pady=(0, 8), padx=20, fill="x")
        self.file_label = ctk.CTkLabel(sidebar, text="No file selected", font=self._font(14),
                                       text_color=c["text_dim"], wraplength=340, justify="left")
        self.file_label.pack(pady=(0, 20), padx=20, anchor="w")

        # Tree
        self.tree_container = ctk.CTkFrame(sidebar, fg_color="transparent")
        self._section_label(self.tree_container, "Tree").pack(anchor="w", padx=20)
        self.tree_dropdown = self._combo(self.tree_container, command=self.on_tree_change)
        self.tree_dropdown.pack(pady=(5, 20), padx=20, fill="x")

        # Options
        self.options_container = ctk.CTkFrame(sidebar, fg_color="transparent")
        oc = self.options_container
        self._section_label(oc, "Plot Type").pack(anchor="w", padx=20)
        self.plot_type = ctk.CTkSegmentedButton(oc, values=MODES, font=self._font(14), command=self.toggle_mode,
                                                selected_color=c["accent"], selected_hover_color=c["accent_hover"],
                                                height=40)
        self.plot_type.pack(pady=(5, 20), padx=20, fill="x")
        self.plot_type.set("1D Hist")

        self.branch_x_label = self._section_label(oc, "Branch (X)")
        self.branch_x_label.pack(anchor="w", padx=20)
        self.branch_dropdown = self._combo(oc)
        self.branch_dropdown.pack(pady=(5, 20), padx=20, fill="x")

        self.branch_y_label = self._section_label(oc, "Branch (Y)")
        self.branch_y_dropdown = self._combo(oc)

        self.param_toggle_btn = ctk.CTkButton(oc, text="Show Parameters", font=self._font(15, True),
                                              fg_color="transparent", border_width=1, border_color=c["border"],
                                              text_color=c["text_dim"], hover_color=c["bg"],
                                              command=self.toggle_parameters, corner_radius=6, height=40)
        self.param_toggle_btn.pack(padx=20, fill="x", pady=(10, 0))

        pf = self.param_frame = ctk.CTkFrame(oc, fg_color="transparent")
        self.lbl_bins_x, self.bins_x_slider = self._slider(pf, lambda v: f"X Bins: {int(v)}", 5, 400, 395, 60)
        self.lbl_bins_y, self.bins_y_slider = self._slider(pf, lambda v: f"Y Bins: {int(v)}", 5, 400, 395, 60)
        self.lbl_size, self.size_slider = self._slider(pf, lambda v: f"Marker Size: {int(v)}", 1, 150, 149, 10)
        self.lbl_line_width, self.line_width_slider = self._slider(
            pf, lambda v: f"Line Width: {v:.1f}", 0.0, 5.0, 50, 1.0)
        self.lbl_alpha, self.alpha_slider = self._slider(pf, lambda v: f"Opacity: {v:.1f}", 0.1, 1.0, 9, 0.8)

        self.lbl_color = ctk.CTkLabel(pf, text="Color", font=self._font(15), text_color=c["text_dim"])
        self.color_dropdown = ctk.CTkOptionMenu(pf, values=list(COLORS), font=self._font(15),
                                                dropdown_font=self._font(15), corner_radius=6, height=35)
        self.color_dropdown.set("Blue")
        self.lbl_marker = ctk.CTkLabel(pf, text="Marker Style", font=self._font(15), text_color=c["text_dim"])
        self.marker_dropdown = ctk.CTkOptionMenu(pf, values=list(MARKERS), font=self._font(15),
                                                 dropdown_font=self._font(15), corner_radius=6, height=35)
        self.marker_dropdown.set("Circle")
        self.lbl_events = ctk.CTkLabel(pf, text="Entry limit (empty or 0 = all)", font=self._font(15),
                                       text_color=c["text_dim"])
        self.event_entry = ctk.CTkEntry(pf, font=self._font(15), placeholder_text="100000", corner_radius=6,
                                        border_color=c["border"], height=35)
        self.event_entry.insert(0, "100000")

        self.scale_frame = ctk.CTkFrame(pf, fg_color="transparent")
        self.log_x = self._check(self.scale_frame, "Log X")
        self.log_y = self._check(self.scale_frame, "Log Y")
        self.log_z = self._check(self.scale_frame, "Log Z")
        self.show_errors = self._check(self.scale_frame, "Errors")
        self.norm_hist = self._check(self.scale_frame, "Norm")

        # Bottom actions (outside the scrollable sidebar so they are always visible)
        bottom = ctk.CTkFrame(self, fg_color=c["sidebar"], corner_radius=0, border_width=1, border_color=c["border"])
        bottom.grid(row=1, column=0, sticky="nsew")
        self.status_label = ctk.CTkLabel(bottom, text="Load a ROOT file to begin", font=self._font(14),
                                         text_color=c["text_dim"], wraplength=360, justify="left")
        self.status_label.pack(pady=(12, 8), padx=20)
        self.plot_btn = ctk.CTkButton(bottom, text="Generate Plot", command=self.start_plot_thread, height=56,
                                      font=self._font(18, True), fg_color=c["text"], hover_color="#000000",
                                      corner_radius=10, state="disabled")
        self.plot_btn.pack(fill="x", padx=20)
        ctk.CTkLabel(bottom, text="Made by Satyam Tiwari",
                     font=ctk.CTkFont(family="Georgia", size=14, slant="italic"),
                     text_color="#9CA3AF").pack(pady=(8, 12))

        # Plot area
        self.plot_frame = ctk.CTkFrame(self, fg_color=c["plot_bg"], corner_radius=12, border_width=1,
                                       border_color=c["border"])
        self.plot_frame.grid(row=0, column=1, rowspan=2, padx=25, pady=25, sticky="nsew")
        self.plot_frame.grid_columnconfigure(0, weight=1)
        self.plot_frame.grid_rowconfigure(0, weight=1)

        self.fig = Figure(figsize=(8, 6), dpi=100, facecolor=c["plot_bg"])
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew", padx=15, pady=15)
        tb_frame = ctk.CTkFrame(self.plot_frame, fg_color="transparent")
        tb_frame.grid(row=1, column=0, sticky="ew", padx=15, pady=(0, 10))
        self.toolbar = NavigationToolbar2Tk(self.canvas, tb_frame)
        self.toolbar.config(background=c["plot_bg"])
        self.toolbar.update()
        self.reset_plot_view()

    # ------------------------------------------------------------ status
    def set_status(self, message: str, error: bool = False):
        color = self.colors["error"] if error else self.colors["text_dim"]
        self.after(0, lambda: self.status_label.configure(text=message, text_color=color))

    def set_loading(self, loading: bool, message: Optional[str] = None):
        self.is_loading = loading
        can_plot = not loading and bool(self.branches)
        self.after(0, lambda: self.plot_btn.configure(state="normal" if can_plot else "disabled"))
        self.after(0, lambda: self.file_btn.configure(state="disabled" if loading else "normal"))
        if message is not None:
            self.set_status(message)

    @staticmethod
    def _run_bg(fn):
        threading.Thread(target=fn, daemon=True).start()

    # ------------------------------------------------------------- files
    def select_file(self):
        f = filedialog.askopenfilename(filetypes=[("ROOT files", "*.root"), ("All files", "*.*")])
        if f:
            self.open_file(f)

    def open_file(self, path: str):
        if not os.path.isfile(path):
            self.set_status(f"File not found: {path}", error=True)
            return
        self.file_path = path
        self.branches = []
        self.file_label.configure(text=os.path.basename(path))

        def _load():
            self.set_loading(True, "Reading ROOT structure...")
            try:
                trees = list_trees(path)
            except Exception as exc:
                self.set_loading(False)
                self.set_status(f"Could not read file: {exc}", error=True)
                return
            self.after(0, lambda: self._show_trees(trees))
            self.set_loading(False, "Select a tree" if trees else None)
            if not trees:
                self.set_status("No TTrees found in this file", error=True)

        self._run_bg(_load)

    def _show_trees(self, trees):
        self.options_container.pack_forget()
        self.reset_plot_view()
        if not trees:
            self.tree_container.pack_forget()
            return
        self.tree_dropdown.configure(values=[SELECT_TREE] + trees)
        self.tree_container.pack(fill="x", pady=(0, 10), after=self.file_label)
        if len(trees) == 1:
            self.tree_dropdown.set(trees[0])
            self.on_tree_change(trees[0])
        else:
            self.tree_dropdown.set(SELECT_TREE)

    def on_tree_change(self, tree_name):
        self.reset_plot_view()
        self.branches = []
        if tree_name == SELECT_TREE:
            self.options_container.pack_forget()
            self.set_loading(False)
            return
        path = self.file_path

        def _load():
            self.set_loading(True, "Loading branches...")
            try:
                branches = list_branches(path, tree_name)
            except Exception as exc:
                self.set_loading(False)
                self.set_status(f"Could not read tree: {exc}", error=True)
                return
            self.after(0, lambda: self._show_branches(branches))

        self._run_bg(_load)

    def _show_branches(self, branches):
        self.branches = branches
        if not branches:
            self.options_container.pack_forget()
            self.set_loading(False)
            self.set_status("This tree has no numeric branches", error=True)
            return
        self.branch_dropdown.configure(values=branches)
        self.branch_y_dropdown.configure(values=branches)
        self.branch_dropdown.set(branches[0])
        self.branch_y_dropdown.set(branches[1] if len(branches) > 1 else branches[0])
        self.options_container.pack(fill="x")
        self.toggle_mode(self.plot_type.get())
        self.set_loading(False, f"{len(branches)} numeric branches. Ready to plot")

    # ----------------------------------------------------------- options
    def toggle_parameters(self):
        if self.params_visible:
            self.param_frame.pack_forget()
            self.param_toggle_btn.configure(text="Show Parameters")
        else:
            self.param_frame.pack(fill="x", padx=20, pady=15, after=self.param_toggle_btn)
            self.update_ui_context()
            self.param_toggle_btn.configure(text="Hide Parameters")
        self.params_visible = not self.params_visible

    def toggle_mode(self, mode):
        if mode == "1D Hist":
            self.branch_y_label.pack_forget()
            self.branch_y_dropdown.pack_forget()
        else:
            self.branch_y_label.configure(text="Overlay Branch" if mode == "Overlaid Hist" else "Branch (Y)")
            self.branch_y_label.pack(anchor="w", padx=20, after=self.branch_dropdown)
            self.branch_y_dropdown.pack(pady=(5, 20), padx=20, fill="x", after=self.branch_y_label)
        self.update_ui_context()

    def update_ui_context(self):
        mode = self.plot_type.get()
        for w in self.param_frame.winfo_children():
            w.pack_forget()
        for w in self.scale_frame.winfo_children():
            w.pack_forget()

        def show(*widgets):
            for w in widgets:
                if isinstance(w, ctk.CTkLabel):
                    w.pack(anchor="w")
                else:
                    w.pack(fill="x", pady=(0, 15))

        checks = [self.log_x, self.log_y]
        if mode in ("1D Hist", "Overlaid Hist"):
            show(self.lbl_bins_x, self.bins_x_slider, self.lbl_line_width, self.line_width_slider)
            self._set_color_choices(list(COLORS), "Blue")
            checks += [self.show_errors, self.norm_hist]
        elif mode == "2D Hist":
            show(self.lbl_bins_x, self.bins_x_slider, self.lbl_bins_y, self.bins_y_slider)
            self._set_color_choices(CMAPS, "viridis")
            checks += [self.log_z]
        else:
            show(self.lbl_size, self.size_slider, self.lbl_marker, self.marker_dropdown)
            self._set_color_choices(list(COLORS), "Blue")
        show(self.lbl_alpha, self.alpha_slider)
        if mode != "Overlaid Hist":
            self.lbl_color.configure(text="Color map" if mode == "2D Hist" else "Color")
            show(self.lbl_color, self.color_dropdown)
        show(self.lbl_events, self.event_entry)
        for chk in checks:
            chk.pack(side="left", padx=(0, 12))
        self.scale_frame.pack(fill="x", pady=(5, 5))

    def _set_color_choices(self, values, default):
        self.color_dropdown.configure(values=values)
        if self.color_dropdown.get() not in values:
            self.color_dropdown.set(default)

    # ------------------------------------------------------------ plotting
    def parse_inputs(self) -> Optional[dict]:
        tree = self.tree_dropdown.get()
        if tree == SELECT_TREE or not self.branches:
            self.set_status("Select a tree first", error=True)
            return None
        num_str = self.event_entry.get().strip().replace("_", "").replace(",", "")
        try:
            num = int(float(num_str)) if num_str else 0
        except ValueError:
            self.set_status("Entry limit must be a whole number", error=True)
            return None
        mode = self.plot_type.get()
        bx, by = self.branch_dropdown.get(), self.branch_y_dropdown.get()
        if bx not in self.branches or (mode != "1D Hist" and by not in self.branches):
            self.set_status("Select valid branches", error=True)
            return None
        return {
            "path": self.file_path, "tree": tree, "mode": mode, "branch_x": bx, "branch_y": by,
            "bins_x": int(self.bins_x_slider.get()), "bins_y": int(self.bins_y_slider.get()),
            "size": float(self.size_slider.get()), "alpha": float(self.alpha_slider.get()),
            "line_width": float(self.line_width_slider.get()),
            "marker": MARKERS.get(self.marker_dropdown.get(), "o"),
            "color": self.color_dropdown.get(), "num": num,
            "norm": bool(self.norm_hist.get()), "errors": bool(self.show_errors.get()),
            "log_x": bool(self.log_x.get()), "log_y": bool(self.log_y.get()), "log_z": bool(self.log_z.get()),
        }

    def start_plot_thread(self):
        if self.is_loading:
            return
        params = self.parse_inputs()
        if params:
            self._run_bg(lambda: self._load_and_plot(params))

    def _load_and_plot(self, p):
        self.set_loading(True, "Reading data...")
        try:
            if p["mode"] == "1D Hist":
                data = (read_branch(p["path"], p["tree"], p["branch_x"], p["num"]),)
            elif p["mode"] == "Overlaid Hist":
                data = (read_branch(p["path"], p["tree"], p["branch_x"], p["num"]),
                        read_branch(p["path"], p["tree"], p["branch_y"], p["num"]))
            else:
                data = read_branches(p["path"], p["tree"], p["branch_x"], p["branch_y"], p["num"])
        except Exception as exc:
            self.set_loading(False)
            self.set_status(f"Could not read data: {exc}", error=True)
            return
        self.after(0, lambda: self._render(p, data))

    def _render(self, p, data):
        try:
            self._clear()
            renderer = {
                "1D Hist": self._render_1d, "Overlaid Hist": self._render_overlaid,
                "2D Hist": self._render_2d, "Scatter": self._render_scatter,
            }[p["mode"]]
            n = renderer(p, *data)
            self._style_plot()
            self.canvas.draw_idle()
            self.set_loading(False, f"Plotted {n:,} values")
        except Exception as exc:
            self.reset_plot_view()
            self.set_loading(False)
            self.set_status(f"Plot failed: {exc}", error=True)

    def _render_1d(self, p, data):
        edges = common_bins([data], p["bins_x"], log=p["log_x"])
        h = histogram_errors(data, edges, density=p["norm"])
        color = COLORS.get(p["color"], p["color"])
        self.ax.stairs(h.counts, h.edges, fill=True, color=color, alpha=p["alpha"])
        if p["line_width"] > 0:
            self.ax.stairs(h.counts, h.edges, color="black", linewidth=p["line_width"])
        if p["errors"]:
            self.ax.errorbar(h.centers, h.counts, yerr=h.errors, fmt="none", ecolor=self.colors["text"],
                             capsize=2, elinewidth=1)
        self._labels(p["branch_x"], "Density" if p["norm"] else "Entries", f"Distribution of {p['branch_x']}")
        self._scales(p)
        return data.size

    def _render_overlaid(self, p, dx, dy):
        edges = common_bins([dx, dy], p["bins_x"], log=p["log_x"])
        for d, name, c in ((dx, p["branch_x"], COLORS["Blue"]), (dy, p["branch_y"], COLORS["Red"])):
            h = histogram_errors(d, edges, density=p["norm"])
            self.ax.stairs(h.counts, h.edges, color=c, linewidth=p["line_width"] + 1, alpha=p["alpha"],
                           label=f"{name} ({d.size:,})")
            if p["errors"]:
                self.ax.errorbar(h.centers, h.counts, yerr=h.errors, fmt="none", ecolor=c, capsize=2, alpha=0.6)
        self.ax.legend(frameon=False, fontsize=12)
        self._labels("Value", "Density" if p["norm"] else "Entries", f"{p['branch_x']} vs {p['branch_y']}")
        self._scales(p)
        return dx.size + dy.size

    def _render_2d(self, p, x, y):
        ex = common_bins([x], p["bins_x"], log=p["log_x"])
        ey = common_bins([y], p["bins_y"], log=p["log_y"])
        norm = LogNorm() if p["log_z"] else None
        h = self.ax.hist2d(x, y, bins=[ex, ey], cmap=p["color"], alpha=p["alpha"], norm=norm,
                           cmin=1 if p["log_z"] else None)
        self.cbar = self.fig.colorbar(h[3], ax=self.ax)
        self.cbar.outline.set_visible(False)
        self._labels(p["branch_x"], p["branch_y"], f"{p['branch_y']} vs {p['branch_x']}")
        self._scales(p)
        return x.size

    def _render_scatter(self, p, x, y):
        color = COLORS.get(p["color"], p["color"])
        self.ax.scatter(x, y, s=p["size"], alpha=p["alpha"], c=color, marker=p["marker"],
                        edgecolors="none", rasterized=x.size > 50_000)
        self._labels(p["branch_x"], p["branch_y"], f"{p['branch_y']} vs {p['branch_x']}")
        self._scales(p)
        return x.size

    # ------------------------------------------------------------- helpers
    def _labels(self, xlabel, ylabel, title):
        self.ax.set_xlabel(xlabel, fontsize=13, color=self.colors["text"])
        self.ax.set_ylabel(ylabel, fontsize=13, color=self.colors["text"])
        self.ax.set_title(title, fontsize=18, pad=20, color=self.colors["text"], weight="bold")

    def _scales(self, p):
        self.ax.set_xscale("log" if p["log_x"] else "linear")
        self.ax.set_yscale("log" if p["log_y"] else "linear")

    def _clear(self):
        if self.cbar is not None:
            try:
                self.cbar.remove()
            except Exception:
                pass
            self.cbar = None
        self.ax.clear()

    def reset_plot_view(self):
        self._clear()
        self.ax.set_title("No data selected", fontsize=14, color=self.colors["text_dim"])
        self.canvas.draw_idle()

    def _style_plot(self):
        self.ax.grid(True, linestyle="-", alpha=0.6, color=self.colors["border"])
        self.ax.set_axisbelow(True)
        for side in ("top", "right"):
            self.ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            self.ax.spines[side].set_color(self.colors["border"])
        self.ax.tick_params(colors=self.colors["text_dim"], labelsize=12)
        self.fig.tight_layout()

    def _on_close(self):
        self.quit()
        self.destroy()


def run(path: Optional[str] = None) -> None:
    """Open the viewer window (optionally with a file) and block until closed."""
    RootViewer(path).mainloop()
