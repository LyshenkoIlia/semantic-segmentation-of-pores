"""Save separated truth in clean, merged noisy image in noisy."""
import json
import random
import uuid
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
from src.config_loader import ConfigLoader
from src.pore_generator import PoreGenerator
from src.image_processor import ImageProcessor
from src.truth_clean import make_clean


def save(path,array):
    if not cv2.imwrite(str(path),array):
        raise OSError(f"Cannot save {path}")


def main():
    base=Path(__file__).resolve().parent
    config=ConfigLoader(str(base/"config.json")).load()
    overlap=config.setdefault("overlap_settings",{})
    maximum=float(overlap.get("max_overlap_area_percent",overlap.get("target_area_percent",15)))
    overlap["target_area_percent"]=maximum
    if "merged_particles_percent" in overlap:
        overlap["paired_fraction"]=float(overlap["merged_particles_percent"])/100
    seed=config.get("random_seed",42)
    random.seed(seed)
    np.random.seed(seed)
    generator=PoreGenerator(config)
    processor=ImageProcessor(config)
    output=config.get("output_settings",{})
    clean_dir=base/output.get("clean_dir","output/clean")
    noisy_dir=base/output.get("noisy_dir","output/noisy")
    attention_dir=base/output.get("attention_dir","output/attention")
    if clean_dir.resolve()==noisy_dir.resolve():
        raise ValueError("clean_dir and noisy_dir must be different")
    clean_dir.mkdir(parents=True,exist_ok=True)
    noisy_dir.mkdir(parents=True,exist_ok=True)
    attention_dir.mkdir(parents=True,exist_ok=True)
    settings=config.get("truth_settings",{})
    gap=int(settings.get("gap_pixels",1))
    retries=int(settings.get("max_sample_attempts",30))
    if retries<1:
        raise ValueError("max_sample_attempts must be positive")
    run_id=uuid.uuid4().hex[:8]
    report={"run_id":run_id,"seed":seed,"clean_source":"generator_instance_masks",
            "overlap_reference":"smaller_pore","max_overlap_percent":maximum,"images":[]}
    report_path=base/f"generation_{run_id}.json"
    total=int(config.get("image_settings",{}).get("total_images",5))
    for index in tqdm(range(total),desc="Generating clean/noisy pairs"):
        for attempt in range(retries):
            merged=generator.generate_image()
            if not hasattr(generator,"instance_masks"):
                raise RuntimeError("This update requires the previously supplied overlap generator with instance_masks, not the initial original generator.")
            masks=generator.instance_masks
            try:
                clean,labels,attention=make_clean(masks,merged.shape,gap)
            except ValueError:
                if attempt==retries-1:
                    raise
                continue
            pairs=getattr(generator,"pairs",[])
            if any(not 0<float(p["actual_percent"])<=maximum for p in pairs):
                raise RuntimeError("Overlap exceeds maximum. Replace src/overlap.py from this archive.")
            break
        # Noise is added to the merged mask, NOT to clean with gaps.
        noisy=processor.add_complete_noise(merged.copy())
        name=f"{run_id}_{index:04d}"
        save(clean_dir/f"{name}_clean.png",clean)
        save(noisy_dir/f"{name}_noisy.png",noisy)
        # Attention map: binary mask (0/255) where split/gap pixels require high priority.
        save(attention_dir/f"{name}_attention.png",(attention>0).astype(np.uint8)*255)
        n=len(masks)
        report["images"].append({"name":name,"pore_count":n,"clean_component_count":n,
            "sample_attempts":attempt+1,"pairs":pairs,
            "actual_merged_particles_percent":100*2*len(pairs)/n if n else 0,
            "instances":getattr(generator,"instances",[])})
        report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Clean:",clean_dir)
    print("Noisy:",noisy_dir)
    print("Attention:",attention_dir)
    print("Report:",report_path)


if __name__=="__main__":
    main()
