import os
import matplotlib.pyplot as plt
from data_visualizer import plot_processed_sensor_data, plot_impedance, plot_impedance_2
import glob
import time

def parse_directory(directory):
    for root, dirs, files in os.walk(directory):
        for dir in dirs:
            subdirectory = os.path.join(root, dir)
            if len(subdirectory.split(os.sep)) == 3:
                plot_processed_sensor_data(subdirectory)
                input("Press spacebar to continue...")

if __name__ == "__main__":

    device = input("Enter the device number: ")
    name = input("Enter the folder name: ")

    directory = f"/home/pranavnnt/workspace/haptic_ws/dataset/device_{device}/{name}/*"

    pattern = ["trial_1.txt", "trial_2.txt", "trial_3.txt", "trial_4.txt", "trial_5.txt"]

    for foldername in sorted(glob.glob(directory), key=os.path.getctime):
        for trial in pattern:
            # Find all files matching the pattern in the directory
            matching_files = glob.glob(os.path.join(foldername, trial))
            if(len(matching_files) > 0):
                for filename in matching_files:
                    trial_name = os.path.splitext(os.path.basename(filename))[0]
                    print("Processing ", foldername[-11:], " - ", trial_name)
                    # plot_raw_sensor_data(filename, trial_name)
                    plot_processed_sensor_data(filename, trial_name)
                    # plot_rotated_imus(filename, trial_name)
                    # plot_impedance(filename, trial_name)
                    # plot_impedance_2(filename, trial_name)
                    plt.show()
            else:
                print("All trials not present! Folder", foldername[-11:],"may not be valid!!!!")
                break
        print("-------------------------------------------------------------")
        time.sleep(2)
            