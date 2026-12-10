"""
    This program is part of the 'IFORS'-software. It provides a live view of
    the curve-fitting process.
    Copyright (C) 2015  authors: N.K. Luensdorf and J.O. Luensdorf

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""

import time
import numpy as np

try:
    import PyQt5.QtCore as QtCore
    import PyQt5.QtWidgets as Qt
    import matplotlib
    matplotlib.use('qt5agg')
    import matplotlib.pyplot as plt
    plt.style.use('classic')
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_qt5agg import (
        FigureCanvasQTAgg as FigureCanvas)
    import matplotlib.lines as mlines

except ImportError:
    from PyQt4 import QtCore as QtCore
    from PyQt4 import QtGui as Qt
    import matplotlib
    matplotlib.use('qt4agg')
    import matplotlib.pyplot as plt
    plt.style.use('classic')
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_qt4agg import (
        FigureCanvasQTAgg as FigureCanvas)
    import matplotlib.lines as mlines

from ifors_canvas import MyFigureCanvas
from ifors_ifors import (search, optimize_model, PseudoVoigtModel)
from ifors_optimize_python import pseudo_voigt

class MainWindow(Qt.QMainWindow):
    def __init__(self, data, constraints, seed):
        Qt.QMainWindow.__init__(self)

        self.x_e = data['x_e']
        self.y_e = data['y_e']
        self.x_ne = data['x_ne']
        self.y_ne = data['y_ne']

        self.constraints = constraints
        self.seed = seed

        self.figure = Figure(figsize=(13,7))
        self.ax1 = self.figure.add_subplot(1, 2, 1)
        self.ax2 = self.figure.add_subplot(1, 2, 2)

        box1 = self.ax1.get_position()
        box2 = self.ax2.get_position()
        self.ax1.set_position([box1.x0, box1.y0,
                               box1.width, box1.height * 0.95])
        self.ax2.set_position([box2.x0, box2.y0,
                               box2.width, box2.height * 0.95])

        self.canvas = MyFigureCanvas(self.figure)
        self.setCentralWidget(self.canvas)

        self.timer = QtCore.QTimer()
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.step)

        self.t = time.time()

        np.random.seed(self.seed)
        self.start_fit()

    def start_fit(self):
        model = PseudoVoigtModel(self.x_ne, self.y_ne, self.constraints)
        self.gen = search(model, algorithm=optimize_model)

        self.count = 0
        self.percental_diff = []
        self.timer.start()

    def step(self):
        try:
            self.count += 1
            _, self.model = next(self.gen)
            self.timer.start()

        except StopIteration as e:
            print('--- duration %f' % (time.time() - self.t))
            print('--- Final Rating ---', self.model.rating)

        self.err = (self.y_ne-self.model.fit)

        if self.count % 100 == 0:
            self.update_plot(self.model)

    def update_plot(self, model):
        self.ax1.clear()
        self.ax1.plot(self.x_e, self.y_ne, color='blue', label='spectrum data')
        self.ax1.plot(self.x_e, model.fit, color='green',label='fitted data')
        self.ax2.clear()

        baseline = model._baseline
        for i in range(model._data.shape[0]):
            y = pseudo_voigt(model._data[i:i+1,:], self.x_ne)
            self.ax1.plot(self.x_e, y, color='orange')

        self.ax1.plot(self.x_e, baseline, color='black', label='baseline')

        PV_legend_entry = mlines.Line2D([],[], color='orange')
        handles, labels = self.ax1.get_legend_handles_labels()
        labels.append('PV function')
        handles.append(PV_legend_entry)

        self.ax1.legend(handles, labels,bbox_to_anchor=(0., 1.02, 1.,.102),
                        loc=3, ncol=2, mode='expand', fontsize='small',
                        borderaxespad=0.)
        self.ax1.set_ylabel('Scaled intensity [a.u.]')
        self.ax1.set_xlabel('Raman shift $\mathregular{[cm^{-1}]}$')

        peak_ranges = PseudoVoigtModel.peak_indexing(model)
        res = np.diff(self.err)
        for i in peak_ranges:
            res[i] = np.random.normal(loc=np.mean(res), scale=np.std(res))

        difference_vector = np.abs(self.y_ne - pseudo_voigt(
            model._data, self.x_ne))
        self.ax2.plot(self.x_e, difference_vector, color='black', alpha=0.6,
                      label='baseline data')
        self.ax2.plot(self.x_e, self.err,'go',ms=2,label='Residuals')
        self.ax2.plot(self.x_e, model._baseline, color='black',
                      lw=1.5, label='Baseline')
        self.ax2.plot(self.x_e[:-1], res, color='magenta', alpha=0.5,
                      label='1st deriv. Residuals')
        self.ax2.plot(self.x_e[model._peak_positions],
                      self.err[model._peak_positions], 'ro', ms=3,
                      label='possible PV_func position')
        self.ax2.axhline(model.constraints.min_signal_intensity, 
                         c='r',label='min signal intensity')

        self.ax2.legend(bbox_to_anchor=(0., 1.02, 1.,.102), loc=3,
                        ncol=2, mode='expand', fontsize='small',
                        borderaxespad=0.)
        self.ax2.set_ylabel('Scaled intensity [a.u.]')
        self.ax2.set_xlabel('Raman shift $\mathregular{[cm^{-1}]}$')

        self.canvas.draw()

