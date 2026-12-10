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
import matplotlib as mpl
import numpy as np

def evaluate(y1, y2):
    diff = y2 - y1
    return np.sum(diff**2)

def lorentzian(params, x):
    value = np.zeros(x.shape)
    for row in range(params.shape[0]):
        if params[row,2] == 0:
            continue
        value += params[row,0]/(1.+((x-params[row,1])/params[row,2])**2)
    return value

def pseudo_voigt(params,x):
    value = np.zeros(x.shape)
    for row in range(params.shape[0]):
        a = np.abs(params[row,1])/(1 + np.abs(params[row,1]))
        b = 1 - a
        c = ((x - params[row,2]) / params[row,3]) ** 2
        value += params[row,0] * (a / (1 + c) + np.exp(-np.log(2) * c) * b)
    return value

def cut_and_equalize_wn(wavenumber,intensity,start=None,stop=None,):
    """
    This function equalizes the distance between data points and cuts
    the spectrum to a desired range.
    """
    if start == None:
        start = min(wavenumber)
    if stop == None:
        stop = max(wavenumber)
    if start < min(wavenumber):
        start = min(wavenumber)
    if stop > max(wavenumber):
        stop = max(wavenumber)
    ##TODO size needs to be changed, not a fixed number of datapoints, but
    ## a fixed distance is needed.... e.g. 0.1 cm-1
    ## fixed distance to 1 cm-1 if mean distance is greater than 1
    mean_dist = np.mean(np.diff(wavenumber))
    if mean_dist > 1:
        size = 1024#int((stop - start)/mean_dist)
    if mean_dist <= 1:
        size = len(np.where((wavenumber > start) & (wavenumber < stop))[0])

    equal_wn, dist = np.linspace(start,stop,size,retstep=True)
    intensity_interp = np.interp(equal_wn, wavenumber, intensity)
    return equal_wn, intensity_interp, dist

def norm_and_cut(x,y,start_wn=None, stop_wn=None):
    x_equalized, y_equalized, dist_equalized = cut_and_equalize_wn(
        x,y,start=start_wn,stop=stop_wn)
    y_norm_equal = y_equalized/max(y_equalized) * 100
    x_norm_equal = (x_equalized - min(
        x_equalized))/(max(x_equalized) - min(x_equalized)) * 100
    dist_norm = np.mean(np.diff(x_norm_equal))

    treated_data = {'x_e': x_equalized,
                    'y_e': y_equalized,
                    'x_ne': x_norm_equal,
                    'y_ne': y_norm_equal,
                    'dist_e': dist_equalized,
                    'dist_n': dist_norm}
    return treated_data

def find_noise(y, seg_len):
    seg_len = int(seg_len)
    if seg_len % 2 == 0:
        seg_len = seg_len + 1
    x = np.arange(0,len(y),1)
    seg_no = int(len(y)/seg_len)
    segments = []
    seg_minmax = []
    for i in range(seg_no):
        l_idx = i * seg_len
        r_idx = l_idx + seg_len
        if r_idx > len(y):
            r_idx = len(y)

        segments.append(y[l_idx:r_idx])

    for seg in segments:
        #x = np.arange(len(seg))
        #lin_fit = np.poly1d(np.polyfit(x, seg, 1))(x)
        rng = np.max(seg) - np.min(seg)
        seg_minmax.append(rng)
    return np.min(seg_minmax)

def use_filter(intensity, win_size):
    window = np.hanning(win_size)
    y = (np.convolve(intensity, window, mode='valid') / window.sum())
    d = np.diff(intensity)
    ext = np.arange(1, window.size // 2 + 1)
    x_ext = np.hstack(
        ((ext * -d[0])[::-1] + intensity[0], intensity, intensity[-1] +
         ext * d[-1]))
    return (np.convolve(x_ext, window, mode='valid') / window.sum())

def no_peak_regions_idx(wn, regions):
    #get no peak regions into list of lists
    npr = []
    for key in regions:
        idx = np.where((regions[key][0] < wn) & (regions[key][1] > wn))[0]
        npr.extend(idx.tolist())
    return npr

def plotting(data, models, baselines, name):
    # instantiate figure
    figure = plt.figure(figsize=(9,7),facecolor='1')
    ax1 = figure.add_subplot(111)

    # define figure properties
    box1 = ax1.get_position()
    ax1.set_position([box1.x0, box1.y0, box1.width, box1.height * 0.9])
    if int(mpl.__version__[0]) >= 2:
        ax1.set_facecolor('0.75')
    else:
        ax1.set_axis_bgcolor('0.75')
    ax1.set_title('%s'%(name), fontsize='x-small')
    ax1.set_ylabel('Scaled intensity [a.u.]')
    ax1.tick_params(axis='both', which='major', labelsize='small')
    ax1.tick_params(axis='both', which='minor', labelsize='x-small')
    ax1.set_xlabel('Raman shift $\mathregular{[cm^{-1}]}$')

    colors = np.linspace(0.,1.,num=len(models))

    # plot data
    ax1.plot(data['x_e'], data['y_ne'], color='black', label='spectrum data')
    func_handles = []
    func_labels =[]

    for idx,j in enumerate(models):
        baseline = j._baseline
        current_color = cm.hsv(colors[idx])

        plt.plot(data['x_e'],pseudo_voigt(j._data, data['x_ne']) + baseline,
                 color=current_color, alpha=1,
                 label='fitted data - eval. no. %s'%(idx+1))
        plt.plot(data['x_e'], baseline, color=current_color, ls='-.',
                 alpha=0.75, label='baseline - eval. no. %s'%(idx+1))

        func_handles.append(
            mlines.Line2D([],[],color=current_color, alpha=0.5))
        func_labels.append('PV function - eval. no. %s'%(idx+1))

        for i in range(j._data.shape[0]):
            ny = pseudo_voigt(j[i:i+1,:] ,data['x_ne'])
            plt.plot(data['x_e'], ny, color=current_color, alpha=0.5)


    # setup legend
    handles, labels = ax1.get_legend_handles_labels()
    for handle, label in zip(func_handles, func_labels):
        handles.append(handle)
        labels.append(label)

    legend = ax1.legend(handles, labels, bbox_to_anchor=(0.0, 1.05, 1.0,1.205),
                        loc=3, ncol=4, mode='expand', fontsize='x-small',
                        borderaxespad=0.0)
    if int(mpl.__version__[0]) >= 2:
        legend.get_frame().set_facecolor(ax1.get_facecolor())
    else:
        legend.get_frame().set_facecolor(ax1.get_axis_bgcolor())

    if len(models) > 5:
        ax1.set_position([box1.x0, box1.y0,
                          box1.width * 0.5, box1.height * 0.9])

        legend = ax1.legend(handles, labels,
                            loc=(1.1,0.0),
                            ncol=2, mode='expand', fontsize='xx-small',
                            borderaxespad=0.0)
        if int(mpl.__version__[0]) >= 2:
            legend.get_frame().set_facecolor(ax1.get_facecolor())
        else:
            legend.get_frame().set_facecolor(ax1.get_axis_bgcolor())

    # save figure
    plt.savefig('fit_%s.pdf'%(name), facecolor=figure.get_facecolor(),
                bbox_inches=0)
    plt.savefig('fit_%s.png'%(name),facecolor=figure.get_facecolor(),
                bbox_inches=0)
    plt.clf()
    plt.close(figure)

def read_ini(config):
    parameters = {
        'start_wn' : config.getint('Control', 'start_wn'),
        'stop_wn' : config.getint('Control', 'stop_wn'),
        'seed' : config.getint('Control', 'seed'),
        'repetitions' : config.getint('Control', 'repetitions'),
        'plotting' : config.getboolean('Control', 'plotting'),
        'Gui' : config.getboolean('Control', 'Gui'),
        'Cli' : config.getboolean('Control', 'Cli'),
        'min_width' : config.getint('Constraints', 'min_width'),
        'max_width' : config.getint('Constraints', 'max_width'),
        'min_dist' : config.getint('Constraints', 'min_dist'),
        'baseline_mode' : config['Constraints']['baseline_mode'],
        'polynom_order' : config.getint('Constraints', 'polynom_order'),
        'window_size' : config.getfloat('Constraints', 'window_size'),
        'alpha' : config.getfloat('Constraints', 'alpha'),
        'sigma_threshold' : config.getfloat('Constraints', 'sigma_threshold'),
        'noise_intensity' : config.getfloat('Constraints', 'noise_intensity'),
        'max_peak_number' : config.getint('Constraints', 'max_peak_number'),
        'smoothing' : config.getboolean('Control', 'smoothing'),
        'smooth_win_size' : config.getint('Control', 'smooth_win_size'),
        #'enable_regions' : config.getboolean('Control', 'enable_regions'),
        'shuffle_peak_pos' : config.getboolean('Control', 'shuffle_peak_pos')}

    readout = {
        'Cm_readout' : config.getboolean('Readout_type', 'Cm_readout'),
        'Peak_parameters' : config.getboolean(
            'Readout_type', 'Peak_parameters'),
        'Fitted_values' : config.getboolean('Readout_type', 'Fitted_values'),
        'mineral_phases' : config.getboolean('Readout_opts', 'mineral_phases'),
        'plot_results' : config.getboolean('Readout_opts', 'plot_results'),
        'print_mode' : config['Readout_opts']['print_mode'],
        'STA_range_start' : config.getint('Readout_opts','STA_range_start'),
        'STA_range_stop' : config.getint('Readout_opts','STA_range_stop')}

    mineral_peaks = {}

    for peak_range in config['Ignored_peak_ranges']:
        mineral_peaks[peak_range] = [int(i) for i in config[
            'Ignored_peak_ranges'][peak_range].split(',')]
    """
    no_peak_regions = {}

    for region in config['No_peak_regions']:
        no_peak_regions[region] = [int(i) for i in config[
            'No_peak_regions'][region].split(',')]
    """
    estimate_temp = {
        'p1' : config.getfloat('Estimate_temp', 'p1'),
        'p2' : config.getfloat('Estimate_temp', 'p2'),
        'model' : config['Estimate_temp']['model'],
        'plot' : config.getboolean('Estimate_temp', 'plot')}

    return (parameters, readout, mineral_peaks, estimate_temp)#, no_peak_regions)

class Constraints(object):
    def __init__(self):
        self.min_signal_width = 1
        self.max_signal_width = 60
        self.min_signal_intensity = 1
        self.min_signal_distance = 5
        self.alpha = 0.985
        self.sigma_threshold = 0.01
        self.baseline_mode = 'polynom'
        self.polynom_order = 5
        self.window_size = 0.2
        self.max_peak_number = 100

        self.beta = 1
        self.noise_intensity = 2.5

        #self.no_peak_regions = None

    def validate(self, model):

        if model._data.shape[1] == 3:
            widths = model[:,2]
            signal_centers = np.sort(model[:,1])
        if model._data.shape[1] == 4:
            widths = model[:,3]
            signal_centers = np.sort(model[:,2])

        heights = model._data[:,0]
        #signal_idx = []

        #for center in signal_centers:
        #    signal_idx.append(np.argmin(np.abs(model.wavenumbers - center)))

        #if np.any(np.in1d(signal_idx, self.no_peak_regions)):
        #    return False

        if np.any(heights <= 0):
            return False

        if np.any(widths <= 0):
            return False

        if np.any(widths < self.min_signal_width):
            return False

        if np.any(widths > self.max_signal_width):
            return False

        if np.any(heights < self.min_signal_intensity):
            return False

        if np.any(signal_centers[1:] - signal_centers[:-1] <
                self.min_signal_distance):
            return False

        return True
