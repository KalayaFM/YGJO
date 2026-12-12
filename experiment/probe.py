"""MuJoCo-only positive and negative control of the obstacle detector."""
import json
from pathlib import Path
import numpy as np
from scene import Contacts, create, reset, plan

def test(geo):
    e = create(geo)
    obs, _ = reset(e, plan()[0])
    sensor = Contacts(e)
    try:
        for x, y, z in [(-.21,0,1.00),(-.06,0,1.00)]:
            for _ in range(32):
                sensor.step += 1
                cmd = np.clip((np.array([x,y,z])-obs["robot0_eef_pos"])*14,-.55,.55)
                obs = e.step([*cmd,0.,0.,0.,-1.])[0]
                sensor.after()
                if sensor.hits:
                    break
        return {"case":geo,"first_hit":sensor.hits[0] if sensor.hits else None}
    finally:
        sensor.close()
        e.close()

if __name__ == "__main__":
    data = [test(g) for g in ["off_path","on_path"]]
    print(data)
    assert not data[0]["first_hit"] and data[1]["first_hit"]
    Path("runs/probe.json").write_text(json.dumps(data,indent=2)+"\n")
