import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, freqz, tf2zpk, group_delay

#Al_zahra Nassif        1220168
#Layali Shoman          1220600
#Haneen Qaisi           1220201

###########################################################  Bandpass Filter Analysis (5–15 Hz)  ##########################################################################################################

fs = 360  # sampling frequency (Hz)
lowcut = 5
highcut = 15
order = 2
nyquist = 0.5 * fs
low = lowcut / nyquist
high = highcut / nyquist

#  bandpass filter
b, a = butter(order, [low, high], btype='band')

# Frequency response
w, h = freqz(b, a, worN=8000)
w_gd, gd = group_delay((b, a))
z, p, k = tf2zpk(b, a)

plt.figure(figsize=(14, 10))
plt.suptitle("Bandpass Filter Analysis (5–15 Hz)", fontsize=16)

# magnitude response
plt.subplot(2, 2, 1)
plt.plot(0.5 * fs * w / np.pi, 20 * np.log10(abs(h)))
plt.title("Magnitude Response")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude (dB)")
plt.grid(True)

# phase response
plt.subplot(2, 2, 2)
plt.plot(0.5 * fs * w / np.pi, np.unwrap(np.angle(h)))
plt.title("Phase Response")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Phase (radians)")
plt.grid(True)

# pole-zero plot
plt.subplot(2, 2, 3)
plt.scatter(np.real(z), np.imag(z), marker='o', label='Zeros')
plt.scatter(np.real(p), np.imag(p), marker='x', label='Poles')
plt.axhline(0, color='black')
plt.axvline(0, color='black')
circle = plt.Circle((0, 0), 1, color='gray', fill=False, linestyle='dotted')
plt.gca().add_artist(circle)
plt.xlim(-1.2, 1.2)
plt.ylim(-1.2, 1.2)
plt.axis('equal')
plt.title("Pole-Zero Plot")
plt.xlabel("Real")
plt.ylabel("Imaginary")
plt.grid(True)
plt.legend()

# group delay
plt.subplot(2, 2, 4)
plt.plot(0.5 * fs * w_gd / np.pi, gd)
plt.title("Group Delay")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Delay (samples)")
plt.grid(True)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

########################################################### Derivative Filter   ##########################################################################################################

# coefficients from the 5-point derivative equation:
# y(nT) = (1/8T)[-x(n-2) - 2x(n-1) + 2x(n+1) + x(n+2)]
deriv_b = np.array([-1, -2, 0, 2, 1]) * (fs / 8)

deriv_a = np.array([1])  # FIR filter 

# frequency response
w, h = freqz(deriv_b, deriv_a, worN=8000)
w_gd, gd = group_delay((deriv_b, deriv_a))
z, p, k = tf2zpk(deriv_b, deriv_a)

# plot all in one figure
plt.figure(figsize=(14, 10))
plt.suptitle("Derivative Filter Analysis (Pan-Tompkins)", fontsize=16)

# magnitude response
plt.subplot(2, 2, 1)
plt.plot(0.5 * fs * w / np.pi, 20 * np.log10(abs(h)))
plt.title("Magnitude Response")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude (dB)")
plt.grid(True)

# phase response
plt.subplot(2, 2, 2)
plt.plot(0.5 * fs * w / np.pi, np.unwrap(np.angle(h)))
plt.title("Phase Response")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Phase (radians)")
plt.grid(True)

# pole-zero Plot
plt.subplot(2, 2, 3)
plt.scatter(np.real(z), np.imag(z), marker='o', label='Zeros')
plt.scatter(np.real(p), np.imag(p), marker='x', label='Poles')
plt.axhline(0, color='black')
plt.axvline(0, color='black')
circle = plt.Circle((0, 0), 1, color='gray', fill=False, linestyle='dotted')
plt.gca().add_artist(circle)
plt.xlim(-1.2, 1.2)
plt.ylim(-1.2, 1.2)
plt.axis('equal')
plt.title("Pole-Zero Plot")
plt.xlabel("Real")
plt.ylabel("Imaginary")
plt.grid(True)
plt.legend()

# group delay
plt.subplot(2, 2, 4)
plt.plot(0.5 * fs * w_gd / np.pi, gd)
plt.title("Group Delay")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Delay (samples)")
plt.grid(True)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()



###########################################################  Moving Window Integration Filter Analysis   ##########################################################################################################


# Create moving average filter coefficients (150ms window)
window_time = 0.15  # 150 ms
N = int(window_time * fs)  # window length in samples
mwi_b = np.ones(N) / N
mwi_a = np.array([1])  # FIR filter

# frequency response
w, h = freqz(mwi_b, mwi_a, worN=8000)
w_gd, gd = group_delay((mwi_b, mwi_a))
z, p, k = tf2zpk(mwi_b, mwi_a)

# plot all in one figure
plt.figure(figsize=(14, 10))
plt.suptitle("Moving Window Integration Filter Analysis", fontsize=16)

# magnitude response
plt.subplot(2, 2, 1)
plt.plot(0.5 * fs * w / np.pi, 20 * np.log10(abs(h)))
plt.title("Magnitude Response")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude (dB)")
plt.grid(True)

# phase response
plt.subplot(2, 2, 2)
plt.plot(0.5 * fs * w / np.pi, np.unwrap(np.angle(h)))
plt.title("Phase Response")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Phase (radians)")
plt.grid(True)

# pole-zero Plot
plt.subplot(2, 2, 3)
plt.scatter(np.real(z), np.imag(z), marker='o', label='Zeros')
plt.scatter(np.real(p), np.imag(p), marker='x', label='Poles')
plt.axhline(0, color='black')
plt.axvline(0, color='black')
circle = plt.Circle((0, 0), 1, color='gray', fill=False, linestyle='dotted')
plt.gca().add_artist(circle)
plt.xlim(-1.2, 1.2)
plt.ylim(-1.2, 1.2)
plt.axis('equal')
plt.title("Pole-Zero Plot")
plt.xlabel("Real")
plt.ylabel("Imaginary")
plt.grid(True)
plt.legend()

# group delay
plt.subplot(2, 2, 4)
plt.plot(0.5 * fs * w_gd / np.pi, gd)
plt.title("Group Delay")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Delay (samples)")
plt.grid(True)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()
