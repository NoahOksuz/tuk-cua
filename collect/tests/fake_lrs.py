"""Stand-in for OSWorld's lib_run_single_cua22.py (installed on the fake box as OSWorld/lib_run_single_cua22.py).
get_unfinished is a copy of the real one, INCLUDING the clean-up that empties every unfinished task dir under the
model dir at start-up (the reason two plain runners must never share a results dir while one of them runs)."""
import os
import shutil


def get_unfinished(action_space, use_model, observation_type, result_dir, total_file_json):
    target_dir = os.path.join(result_dir, action_space, observation_type, use_model)
    if not os.path.exists(target_dir):
        return total_file_json
    finished = {}
    for domain in os.listdir(target_dir):
        finished[domain] = []
        domain_path = os.path.join(target_dir, domain)
        if not os.path.isdir(domain_path):
            continue
        for example_id in os.listdir(domain_path):
            example_path = os.path.join(domain_path, example_id)
            if not os.path.isdir(example_path):
                continue
            if "result.txt" not in os.listdir(example_path):
                for file in os.listdir(example_path):
                    fp = os.path.join(example_path, file)
                    if os.path.isdir(fp) and not os.path.islink(fp):
                        shutil.rmtree(fp)
                    else:
                        os.remove(fp)
            else:
                finished[domain].append(example_id)
    if not finished:
        return total_file_json
    out = {d: list(v) for d, v in total_file_json.items()}
    for domain, examples in finished.items():
        if domain in out:
            out[domain] = [x for x in out[domain] if x not in examples]
    return out


def get_result(action_space, use_model, observation_type, result_dir):
    return None
