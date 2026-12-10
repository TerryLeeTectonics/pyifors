"""
    This program is part of the 'IFORS'-software. It used in the live view of 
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

try:
    import PyQt5.QtCore as QtCore
    from matplotlib.backends.backend_qt5agg import (
        FigureCanvasQTAgg as FigureCanvas)
except ImportError:
    from PyQt4 import QtCore as QtCore
    from matplotlib.backends.backend_qt4agg import (
        FigureCanvasQTAgg as FigureCanvas)

class MyFigureCanvas(FigureCanvas):
    def __init__(self, *args, **kwargs):
        FigureCanvas.__init__(self, *args, **kwargs)

        self.setAttribute(QtCore.Qt.WA_OpaquePaintEvent, False)
        self.figure.set_frameon(False)

    def draw(self):
        self.get_renderer().clear()
        return FigureCanvas.draw(self)

