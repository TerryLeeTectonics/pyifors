"""
    This program is part of the 'IFORS'-software. It contains the fundamental
    functions of the software.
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

import numpy as np
from ifors_optimize_python import (pseudo_voigt, Constraints, evaluate)

Infinity = float('inf')


class BaseModel(object):
    def __init__(self, wavenumbers, intensities):
        self.wavenumbers = wavenumbers
        self.intensities = intensities
        self._fit = None
        self._rating = None
        self._data = None
        self._baseline = np.zeros_like(wavenumbers)
        self._peak_indices = None
        self._peak_positions = None

    def __setitem__(self, key, value):
        self._rating = None
        self._fit = None
        self._data[key] = value

    def __getitem__(self, key):
        return self._data[key]

    def copy(self):
        copy = type(self).__new__(type(self))
        copy.wavenumbers = self.wavenumbers
        copy.intensities = self.intensities
        copy._fit = self._fit
        copy._rating = self._rating
        copy._data = self._data.copy()
        copy._peak_positions = self._peak_positions
        return copy

    @property
    def size(self):
        return self._data.size

    @property
    def rows(self):
        return self._data.shape[0]

    @property
    def columns(self):
        return self._data.shape[1]

    @property
    def fit(self):
        if self._fit is None:
            self._fit = self._calculate_fit()
        return self._fit

    @property
    def rating(self):
        if self._rating is None:
            self._rating = self._evaluate()
        return self._rating

    def _evaluate(self):
        raise NotImplementedError()

    def _calculate_fit(self):
        raise NotImplementedError()

    def extend(self):
        raise NotImplementedError()



class PseudoVoigtModel(BaseModel):
    def __init__(self, wavenumbers, intensities, constraints):
        BaseModel.__init__(self, wavenumbers, intensities)
        self.constraints = constraints
        self._data = np.zeros((0, 4))
        self._smooth_window_len = int(len(
            self.wavenumbers) * self.constraints.window_size)
        if self._smooth_window_len % 2 == 0:
            self._smooth_window_len = self._smooth_window_len + 1
        print('window_size', self._smooth_window_len)
        self._smooth_window = np.hanning(self._smooth_window_len)
        self._window_weights = np.convolve(
            np.ones_like(self.wavenumbers), self._smooth_window, mode='same')

    def copy(self):
        copy = BaseModel.copy(self)
        copy.constraints = self.constraints
        copy._smooth_window = self._smooth_window
        copy._window_weights = self._window_weights
        return copy

    def _evaluate(self):
        if not self.constraints.validate(self):
            return Infinity

        return evaluate(self._calculate_fit(), self.intensities)

    def _calculate_fit(self):
        data = pseudo_voigt(self._data, self.wavenumbers)
        # Estimate the baseline by smoothing the difference between signals and
        # measured data.
        # The difference is smoothed using a convolve filter. Missing data on
        # the borders is linearly extrapolated.
        # FIXME This needs to be cleaned up.
        diff = self.intensities - data
        if self.constraints.baseline_mode == 'window_filter':
            y = (np.convolve(diff, self._smooth_window, mode='valid') /
                self._smooth_window.sum())
            d = np.diff(y)
            ext = np.arange(1, self._smooth_window.size // 2 + 1)
            x_ext = np.hstack(
                ((ext * -d[0])[::-1] + diff[0], diff, diff[-1] +  ext * d[-1]))
            self._baseline = (
                np.convolve(x_ext, self._smooth_window, mode='valid') /
                self._smooth_window.sum())
            self._baseline[self._baseline < 0] = 0

        if self.constraints.baseline_mode == 'polynom':
            self._baseline = np.poly1d(
                np.polyfit(self.wavenumbers,diff,
                           self.constraints.polynom_order))(self.wavenumbers)
            self._baseline[self._baseline < 0] = 0

        if self.constraints.baseline_mode == 'off':
            self._baseline = np.zeros_like(self.wavenumbers)

        return data + self._baseline

    def peak_indexing(self):
        indices = []
        single_indices = []
        for row in self._data:
            center, width = row[2], row[3]
            par = width * (width + width/4)**-(2/3)
            center_idx = np.where(((center - par) < self.wavenumbers[:-1]) &
                                  (self.wavenumbers[:-1] < (center + par)))[0]
            indices.extend(center_idx)
            single_indices.append(center_idx)
        return indices

    def min_height_estimation(self, fit, indices):
        residual =  np.diff(self.intensities - fit)
        for i in indices:
            residual[i] = np.random.normal(
                loc=np.mean(residual), scale=np.std(residual))

        ## standard deviation for the 1st derivative of the residuals is not a
        ## good approximation to the noise. The spread (max - min) of the 1st
        ## derivative of the residuals is a better approximation.

        #min_signal_intensity = np.std(residual) * self.constraints.noise_intensity
        min_signal_intensity = (
            max(residual)-min(residual)) * self.constraints.noise_intensity
        return min_signal_intensity

    def estimate_peak_positions(self, residual, indices):
        above_threshold = np.where(
            residual > self.constraints.min_signal_intensity)[0]
        sig_free_idx = np.in1d(np.arange(len(self.wavenumbers)),indices)
        peak_idx = []
        for i,j in zip(above_threshold[:-1], above_threshold[1:]):
            local_diff = j-i
            if local_diff == 1:
                peak_idx.append(i)
                peak_idx.append(j)

        peak_idx = np.unique(peak_idx)
        a = np.in1d(peak_idx, np.arange(
            len(self.wavenumbers))[sig_free_idx],invert=True)
        peak_idx = peak_idx[a]
        if len(peak_idx) == 0:
            return []
        sorted_positions = np.argsort(residual[peak_idx])[::-1]
        peak_positions = peak_idx[sorted_positions]
        if self.constraints.shuffle_peak_pos:
            np.random.shuffle(peak_positions)
        return peak_positions

    def extend(self):
        best_model = self._data.copy()
        extend_fit = self._calculate_fit()
        best_rating = self.rating
        self._data = np.append(self._data, np.ones((1, 4)), axis=0)

        self._rating = None
        extend_residual = self.intensities - extend_fit

        #compute minimum height
        indices = self.peak_indexing()
        self._peak_positions = self.estimate_peak_positions(
            extend_residual, indices)

        if len(self._peak_positions) == 0:
            return

        print('min_signal_intensity', self.constraints.min_signal_intensity)

        for pos in self.wavenumbers[self._peak_positions]:
            self._data[-1] = (
                self.constraints.min_signal_intensity, 0, pos,
                self.constraints.min_signal_width)
            rating = self._evaluate()
            print('Testing position: ', pos, 'best_rating', best_rating,
                  'rating', rating)

            if rating < best_rating:
                best_rating = rating
                best_model = self._data.copy()
                self._fit = None
                self._rating = best_rating
                self._data = best_model
                print('peak position', pos)
                return


def optimize_model(model, steps=200, increment=5, mutation_rate=0.1):
    size = model.size
    rows = model.rows
    columns = model.columns
    sigma = np.ones(size) * 2
    idx = 0
    ofs = 0
    alpha = model.constraints.alpha
    sum_sigma = np.sum(sigma)

    candidate = model.copy()
    while sum_sigma > model.constraints.sigma_threshold * size:
        ofs += np.random.uniform(sum_sigma)
        while ofs > sigma[idx]:
            ofs -= sigma[idx]
            idx = (idx + 1) % size

        row = idx // columns
        column = idx % columns

        value = candidate[row, column]
        r = np.random.normal(0, sigma[idx])
        candidate[row, column] += r

        if candidate.rating > model.rating:
            candidate[row, column] = value
            sigma[idx] *= alpha
        else:
            model = candidate.copy()
            sigma[idx] = sigma[idx] * alpha + (1 - alpha) * abs(r)

        sum_sigma = np.sum(sigma)

        yield candidate, model

def search(model, algorithm=optimize_model):
    peaks=model.constraints.max_peak_number
    for peak in range(peaks):
        print('adding peak', model.rating)
        candidate = model.copy()
        candidate.extend()
        print('model rating', candidate.rating, model.rating)

        if candidate.rating >= model.rating:
            print('found no improvement')
            return

        model = candidate

        print('Improve')
        search = algorithm(model)
        for step, (model, base) in enumerate(search):
            yield model, base
        print('rating after improve',model.rating)
        print('## model ##\n',model._data)
