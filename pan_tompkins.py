import wfdb                       # library to read ECG records from PhysioNet
import numpy as np                
import matplotlib.pyplot as plt   # for plotting ECG signals
from scipy.signal import butter, filtfilt ,find_peaks
#Al_zahra Nassif        1220168
#Layali Shoman          1220600
#Haneen Qaisi           1220201


############################################################## signal generation ###########################################################################

# load ECG record 100 from the MIT-BIH database on PhysioNet
record = wfdb.rdrecord('100', pn_dir='mitdb')

# select ECG signal from channel 0 
ecg = record.p_signal[:, 0]       # use first channel of the ECG signal

# get the sampling frequency 
fs = record.fs

# basic information about the signal
print(f"Sampling Rate: {fs} Hz")
print(f"Signal Length: {len(ecg)} samples")

# create a time axis in seconds, matching the length of the ECG signal
t = np.linspace(0, len(ecg) / fs, len(ecg))

#choose the first 10 sec to show 
duration = 10                         # duration to plot in seconds
samples_to_plot = int(fs * duration)  # number of samples to plot

# plot the first duration seconds of the ECG signal
plt.figure(figsize=(14, 4))           # set figure size for better visibility
plt.plot(t[:samples_to_plot], ecg[:samples_to_plot], label='Original ECG')  # Plot ECG vs time

#label the axes and add a title
plt.xlabel('Time (s)')               
plt.ylabel('Amplitude')
plt.title(f'ECG Signal (First {duration} Seconds) - Record 100')

#add gridlines and legend
plt.grid(True)
plt.legend()

# adjust layout and display the plot
plt.tight_layout()
plt.show()

############################################################## Bandpass filter ###########################################################################

# bandpass filter --> pass frequencies  (5-15 Hz)
def bandpass_filter(signal, fs, lowcut=5, highcut=15, order=2):
    nyquist = 0.5 * fs                 # fc  = half the sampling rate  ---> fs /2
    low = lowcut / nyquist             # normalize the low cutoff frequency
    high = highcut / nyquist           # normalize the high cutoff frequency
    b, a = butter(order, [low, high], btype='band')  # design a bandpass filter
    filtered = filtfilt(b, a, signal)  # apply filter using zero-phase filtering
    return filtered

# apply bandpass filter to the ECG signal
filtered_ecg = bandpass_filter(ecg, fs)

# plot original vs filtered signal (first 5 seconds for clarity)
seconds = 5
samples = int(fs * seconds)

plt.figure(figsize=(14, 5))
plt.plot(t[:samples], ecg[:samples], label='Original ECG', alpha=0.5)
plt.plot(t[:samples], filtered_ecg[:samples], label='Filtered ECG (5-15 Hz)', linewidth=2)
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.title(f'ECG Signal Before and After Bandpass Filtering (First {seconds} Seconds)')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

################################################################### Derivative filter to emphasize QRS slope  ######################################################################

def derivative_filter(signal, fs):
    # according to Pan-Tompkins: 5-point derivative
    # y(nT) = (1/8T)[-x(n-2T) - 2x(n-T) + 2x(n+T) + x(n+2T)]
    
    derivative = np.zeros(len(signal))  # create empty array for result

    for i in range(2, len(signal) - 2):
        derivative[i] = (fs/8) * (
            -signal[i - 2]
            - 2 * signal[i - 1]
            + 2 * signal[i + 1]
            + signal[i + 2]
        )

    return derivative

#  derivative filter to bandpassed ECG
derivative_ecg = derivative_filter(filtered_ecg, fs)

plt.figure(figsize=(14, 5))
plt.plot(t[:samples], derivative_ecg[:samples], label='Derivative Output', linewidth=2)
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.title('ECG After Derivative Filtering (First 5 Seconds)')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

####################################################################### Squaring function ##################################################################


# Squaring function to enhance large values and eliminate negatives
def squaring(signal):
    return signal ** 2

#  squaring to the derivative output
squared_ecg = squaring(derivative_ecg)

# plot the squared signal vs derivative
plt.figure(figsize=(14, 5))
plt.plot(t[:samples], derivative_ecg[:samples], label='Derivative Output', alpha=0.5)
plt.plot(t[:samples], squared_ecg[:samples], label='Squared Output', linewidth=2)
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.title('ECG After Squaring (First 5 Seconds)')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()



################################################################# moving window integration ########################################################################

# this function smooths the signal using a moving average
def moving_window_integration(signal, window_size):
    # make a window full of 1s and divide it by its length to make it an average
    window = np.ones(window_size) / window_size

    #  apply this window to the signal to smooth it out using convolution
    integrated = np.convolve(signal, window, mode='same')  

    return integrated  

# use a window of 150ms ( QRS width), so we convert 0.15s to samples
window_size = int(0.15 * fs)

# apply the integration on the squared signal 
integrated_ecg = moving_window_integration(squared_ecg, window_size)

plt.figure(figsize=(14, 5))

# this is the signal before integration 
plt.plot(t[:samples], squared_ecg[:samples], label='Squared ECG', alpha=0.5)

# this is the new smooth signal after moving window integration
plt.plot(t[:samples], integrated_ecg[:samples], label='Integrated ECG (MWI)', linewidth=2)

plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.title('ECG After Moving Window Integration (First 5 Seconds)')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

################################################################# Dual Thresholds ########################################################################

def detect_qrs_dual_threshold(integrated_ecg, fs):
    # find peaks that are far enough (200ms apart) and high enough
    peaks, _ = find_peaks(integrated_ecg, distance=int(0.2 * fs), prominence=0.1)

    # initialize SPKI and NPKI using first 2 seconds
    init_peaks = integrated_ecg[peaks[:int(2 * fs)]]
    SPKI = np.max(init_peaks) if len(init_peaks) > 0 else 0.0
    NPKI = np.min(init_peaks) if len(init_peaks) > 0 else 0.0

    qrs_peaks = []
    qrs_locs = []

    for peak in peaks:
        value = integrated_ecg[peak]

        # compute both thresholds
        THRESHOLD1 = NPKI + 0.25 * (SPKI - NPKI)
        THRESHOLD2 = 0.5 * THRESHOLD1

        if value > THRESHOLD1:
            # strong QRS peak
            qrs_peaks.append(value)
            qrs_locs.append(peak)
            SPKI = 0.125 * value + 0.875 * SPKI
        elif value > THRESHOLD2:
            # weak QRS peak (still acceptable)
            qrs_peaks.append(value)
            qrs_locs.append(peak)
            SPKI = 0.125 * value + 0.875 * SPKI
        else:
            # noise peak
            NPKI = 0.125 * value + 0.875 * NPKI

    return qrs_locs, qrs_peaks

# apply the dual-threshold QRS detection
qrs_locs_dual, qrs_peaks_dual = detect_qrs_dual_threshold(integrated_ecg, fs)

duration_sec = 10
samples = int(fs * duration_sec)

t_short = t[:samples]
ecg_short = integrated_ecg[:samples]

qrs_locs_short = [i for i in qrs_locs_dual if i < samples]

plt.figure(figsize=(15, 5))
plt.plot(t_short, ecg_short, label='Integrated ECG')
plt.plot(t[qrs_locs_short], integrated_ecg[qrs_locs_short], 'ro', label='QRS (Dual Threshold)')
plt.title('QRS Detection Using Dual Thresholding (First 10 Seconds)')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()




############################################################## Adaptive Thresholding using LMS ###########################################################################


# LMS-Based Adaptive Thresholding Function

def lms_adaptive_threshold(signal, learning_rate=0.01):
    
    T = np.zeros(len(signal))
    T[0] = signal[0]  # start threshold from the first value

    for n in range(1, len(signal)):
        error = signal[n] - T[n - 1]
        T[n] = T[n - 1] + learning_rate * error  # LMS update rule

    return T


# QRS detection using Adaptive Threshold

def detect_qrs_lms(signal, adaptive_threshold, fs):

    # minimum distance between QRS peaks (200 ms)
    min_distance = int(0.2 * fs)

    # find local peaks
    peaks, _ = find_peaks(signal, distance=min_distance)

    # filter peaks based on LMS threshold
    qrs_locs = [i for i in peaks if signal[i] > adaptive_threshold[i]]

    return qrs_locs

# apply on Integrated ECG Signal

# calculate adaptive threshold 
adaptive_threshold = lms_adaptive_threshold(integrated_ecg, learning_rate=0.01)

# detect QRS locations based on adaptive threshold
qrs_locs_lms = detect_qrs_lms(integrated_ecg, adaptive_threshold, fs)



duration_sec = 10
samples = int(fs * duration_sec)

# Slice signals for plotting
t_short = t[:samples]
integrated_short = integrated_ecg[:samples]
threshold_short = adaptive_threshold[:samples]
qrs_locs_short = [i for i in qrs_locs_lms if i < samples]

# Plot the result
plt.figure(figsize=(15, 5))
plt.plot(t_short, integrated_short, label='Integrated ECG', color='blue')
plt.plot(t_short, threshold_short, label='Adaptive LMS Threshold', color='red')
plt.plot(t[qrs_locs_short], integrated_ecg[qrs_locs_short], 'go', label='Detected QRS (LMS)', markersize=5)
plt.title('QRS Detection Using LMS-based Adaptive Threshold (First 10 Seconds)')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()




####################################################################  Evaluation   ################################################################################

ann = wfdb.rdann('100', 'atr', pn_dir='mitdb')
true_peaks = ann.sample  # these are the actual R-peak locations

def evaluate_detection(detected_peaks, true_peaks, tolerance=0.1, fs=360):
    tolerance_samples = int(tolerance * fs)
    matched = np.zeros(len(true_peaks), dtype=bool)
    TP = FP = FN = 0

    for d in detected_peaks:
        if np.any(np.abs(true_peaks - d) <= tolerance_samples):
            TP += 1
        else:
            FP += 1

    FN = len(true_peaks) - TP

    sensitivity = TP / (TP + FN)
    precision = TP / (TP + FP)
    f1 = 2 * (precision * sensitivity) / (precision + sensitivity)

    return {
        'TP': TP, 'FP': FP, 'FN': FN,
        'Sensitivity': sensitivity,
        'Precision': precision,
        'F1 Score': f1
    }

results_dual = evaluate_detection(qrs_locs_dual, true_peaks)
results_lms = evaluate_detection(qrs_locs_lms, true_peaks)

print("Dual Threshold Pan-Tompkins:", results_dual)
print("LMS Adaptive Threshold:", results_lms)

################################################################################################# Evaluation on a Noisy ECG Segment #################################################################################################################ر

# define noisy segment
start_sec = 30
end_sec = 40
start_idx = int(start_sec * fs)
end_idx = int(end_sec * fs)

# extract noisy segment
noisy_segment = integrated_ecg[start_idx:end_idx]
t_noisy = t[start_idx:end_idx]

# apply Dual Threshold on noisy segment 
qrs_locs_dual_noisy, _ = detect_qrs_dual_threshold(noisy_segment, fs)

# adjust indices to original signal
qrs_locs_dual_noisy = [start_idx + i for i in qrs_locs_dual_noisy]

# apply LMS Threshold on noisy segment 
adaptive_threshold_noisy = lms_adaptive_threshold(noisy_segment, learning_rate=0.01)
qrs_locs_lms_noisy = detect_qrs_lms(noisy_segment, adaptive_threshold_noisy, fs)
qrs_locs_lms_noisy = [start_idx + i for i in qrs_locs_lms_noisy]

# evaluate both methods 
true_peaks_noisy = [i for i in true_peaks if start_idx <= i < end_idx]

results_dual_noisy = evaluate_detection(qrs_locs_dual_noisy, true_peaks_noisy)
results_lms_noisy = evaluate_detection(qrs_locs_lms_noisy, true_peaks_noisy)

print("Dual Threshold on Noisy Segment (30–40 sec):")
print(results_dual_noisy)

print("\nLMS Adaptive Threshold on Noisy Segment (30–40 sec):")
print(results_lms_noisy)