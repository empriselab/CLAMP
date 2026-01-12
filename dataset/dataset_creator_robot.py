import os
import yaml

from dataset import HapticDataset
from dataset_filter import HapticDatasetFilter


def load_config(path="dataset/config/dataset_config_robot.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def dataset():

    cfg = load_config()
    save_name = cfg["dataset"]["name"]

    base_dataset_file_path = os.path.join(
        os.getcwd(), "data/datasets", f"{save_name}_base.npz"
    )
    filtered_dataset_file_path = os.path.join(
        os.getcwd(), "data/datasets", f"{save_name}_filtered.npz"
    )

    print("Base dataset npz file path:", base_dataset_file_path)
    print("Parallel Jaw:", cfg["dataset"]["parallel_jaw"])

    # ---------------- base dataset ----------------
    if not os.path.exists(base_dataset_file_path):
        print("\033[93mBase dataset does not exist. Creating...\033[0m")

        dataset_obj = HapticDataset(
            save_name=save_name,
            folder=cfg["dataset"]["robot_embodiment"],
            robot_eval=True,
            parallel_jaw=cfg["dataset"]["parallel_jaw"],
        )
        dataset_obj.save_dataset()
    else:
        print("\033[92mBase dataset npz file exists!\033[0m")

    # ---------------- filtered dataset ----------------
    if os.path.exists(filtered_dataset_file_path):
        print("\033[92mFiltered dataset npz file exists!\033[0m")
        print("Onto model training!")
        return

    print("\033[93mFiltered dataset does not exist. Creating...\033[0m")

    dataset_filter_obj = HapticDatasetFilter(
        save_name=save_name,
        allow_heterogenous_surfaces=cfg["filters"]["allow_heterogenous_surfaces"],
        contact_duration_threshold=cfg["filters"]["contact_duration_threshold"],
        img_type=cfg["filters"]["img_type"],
        keep_features=set(cfg["features"]),
        device_folder_allowlist=None,
        parallel_jaw=cfg["dataset"]["parallel_jaw"],
    )

    dataset_filter_obj.keep_material_labels = cfg["materials"]
    dataset_filter_obj.main()


if __name__ == "__main__":
    dataset()
