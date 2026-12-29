"""One fresh fixed-training simulation. Send state, dual RGB frames, task and the generated history."""
import base64
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import urllib.request
import uuid
from panda_client import run_episode
from bounds import values
from episode_format import parse_tasktol_action_json, PROMPT_SCHEMA_VERSION, format_think_assistant_segment
from tasktol.benchmark.environment import BenchmarkEnvironmentConfig, MuJoCoVLABenchmarkEnvironment
from tasktol.benchmark.runner import BenchmarkCase
from tasktol.data.task_sets import fixed_training_tasks
from tasktol.tolerance.oracle import TOLERANCE_MODE_POLICY_PREDICTED

here=Path(__file__).resolve().parent
root=here.parent
p=json.loads((here/"protocol.json").read_bytes())
assert p["model_schema"] == PROMPT_SCHEMA_VERSION and p["tolerance_mode"] == TOLERANCE_MODE_POLICY_PREDICTED
http=urllib.request.build_opener(urllib.request.ProxyHandler({}))


class RecordedEnvironment(MuJoCoVLABenchmarkEnvironment):
    """Record reset and every post-step state, including the terminal one."""
    def start_video(self, path):
        import imageio_ffmpeg, mujoco, subprocess
        self.video_path = path
        self.video_frames = 0
        self.video_renderer = mujoco.Renderer(self.model, height=384, width=512)
        self.encoder = subprocess.Popen([
            imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel","error","-nostdin",
            "-f","rawvideo","-pix_fmt","rgb24","-s","1024x384","-r","10",
            "-i","pipe:0","-an","-filter_threads","1","-c:v","libx264",
            "-threads","1","-preset","veryfast","-crf","18","-pix_fmt","yuv420p",
            "-movflags","+faststart", "-n",str(path)
        ], stdin=subprocess.PIPE)
        self.capture()

    def capture(self):
        import numpy as np
        from tasktol.benchmark.environment import _render
        left = _render(self.video_renderer, self.data, "front_view").copy()
        right = _render(self.video_renderer, self.data, "wrist_camera")
        if not left.any() or not right.any():
            raise RuntimeError("Empty camera frame")
        self.encoder.stdin.write(np.concatenate((left, right), axis=1).tobytes())
        self.video_frames += 1

    def step(self, *args, **kwargs):
        result = super().step(*args, **kwargs)
        if getattr(self,"encoder",None) is not None:
            self.capture()
        return result

    def finish_video(self):
        if getattr(self,"encoder",None) is not None:
            proc,self.encoder = self.encoder,None
            try:
                proc.stdin.close()
            finally:
                rc = proc.wait()
                self.video_renderer.close()
            if rc or self.video_frames != len(self._frames)+1 or self.video_path.stat().st_size < 1000:
                raise RuntimeError("Incomplete MP4")
    
    def publish_video(self, out, index):
        self.finish_video()
        digest = hashlib.sha256(self.video_path.read_bytes()).hexdigest()
        dst = out / f"case_{index:02d}_{digest[:16]}.mp4"
        if dst.exists():
            if hashlib.sha256(dst.read_bytes()).hexdigest()!=digest:
                raise RuntimeError("Video name collision")
        else:
            os.link(self.video_path,dst)
        return dict(file=dst.name,sha256=digest,frames=self.video_frames,
                    fps=10,views=["front_view","wrist_camera"],initial_frame=True)

    def close(self):
        try:
            self.finish_video()
        finally:
            super().close()

class InvalidAction(Exception):
    pass

class ResetVerified(Exception):
    pass


def validate(text):
    try:
        format_think_assistant_segment(text)
        cmd=parse_tasktol_action_json(text)
        if set(cmd["arm"]) != {"x","y","z","roll","pitch","yaw"} or set(cmd["gripper"]) != {"width"}:
            raise ValueError("action keys")
        numbers=[*cmd["arm"].values(),cmd["gripper"]["width"]]
        if len(numbers)!=7 or not all(math.isfinite(x) for x in numbers):
            raise ValueError("nonfinite")
    except (KeyError,ValueError,TypeError,AttributeError,OverflowError) as e:
        raise InvalidAction(type(e).__name__) from e


def one(index,step,port,out,tag,cksha):
    case=p["cases"][index]
    task,seed=case["task"],case["seed"]
    target=out/f"case_{index:02d}.json.gz"
    assert not target.exists()
    scene,ts=next((s,t) for s,t in fixed_training_tasks() if t.task_id==task)
    started=time.time()
    calls=[]
    reset=[]
    def post(endpoint,req):
        if endpoint=="/action":
            assert "state" in req and len(req["images"])==2 and req["turn_index"]==len(calls)
            if not calls:
                reset.extend(hashlib.sha256(base64.b64decode(x,validate=True)).hexdigest() for x in req["images"])
                assert req["task"]==case["instruction"] and reset==case["reset_rgb_sha256"],(task,seed,reset)
                assert req["state"]==case["reset_state"]
                if step==0: raise ResetVerified()
        if step==0: return
        request=urllib.request.Request(f"http://127.0.0.1:{port}{endpoint}",data=json.dumps(req).encode(),headers={"Content-Type":"application/json"})
        with http.open(request,timeout=300) as response:
            body=response.read()
        if endpoint=="/close": return
        res=json.loads(body)
        assert res["checkpoint_step"]==step and res["prompt_schema"]==p["model_schema"]
        calls.append(dict(start=len(env._frames),state=req["state"],response=res))
        validate(res["text"])
        return res

    with tempfile.TemporaryDirectory(dir=out) as temp:
        env=RecordedEnvironment(BenchmarkEnvironmentConfig(output_dir=Path(temp)/"sim",
            robot_uid="panda",fixed_training=True,record_media=False,write_rollout=False,
            height=384,width=512,dataset_task_id=task,single_semantic_subtask=True,
            tolerance_mode=TOLERANCE_MODE_POLICY_PREDICTED,tolerance_prediction_ema_alpha=p["ema_alpha"],
            predicted_tolerance_bounds_only=True))
        assert env.config.use_predicted_bounds_only and p["ema_alpha"]==.25
        try:
            obs=env.reset(BenchmarkCase(scene=scene.runtime_scene,task=ts.runtime_task,seed=seed,
                       instruction=case["instruction"],maximum_steps=p["max_ticks"]))
            if step:
                env.start_video(Path(temp)/"replay.mp4")
            invalid=None
            try:
                trace=run_episode(env,obs,post,episode_id=f"panda_{step}_{index}_{uuid.uuid4().hex}",
                                  max_turns=p["max_turns"],max_ticks=p["max_ticks"],use_tolerance=True)
                assert len(trace)==len(calls)
            except InvalidAction as err:
                invalid=str(err)
                env.mark_timeout()
            except ResetVerified:
                assert step==0
                print("reset verified",index,task,seed,flush=True)
                return
            assert step and reset and calls
            frames=env._frames
            if frames:
                result=env.result().as_dict()
                assert result["frames"]==len(frames)
            else:
                assert invalid
                result=dict(success=False,frames=0,task=task,seed=seed)
            if invalid:
                result.update(success=False,termination_reason="invalid_action")
            for j,call in enumerate(calls):
                call["end"]=calls[j+1]["start"] if j+1<len(calls) else len(frames)
                if invalid and j+1==len(calls): continue
                pred=parse_tasktol_action_json(call["response"]["text"])
                assert set(pred)=={"arm","gripper","rotation_tolerance"}
                call["clipped_prediction"]=values(pred)
                assert call["end"]>call["start"]
                if j+1<len(calls):assert frames[call["end"]-1]["waypoint_end"]["ready"]
                for fr in frames[call["start"]:call["end"]]:
                    logged=fr["policy_task_tolerance_prediction"]
                    assert fr["tolerance"]["mode"]==p["tolerance_mode"]
                    assert logged["descriptor_filter"]["alpha"]==p["ema_alpha"]
                    assert all(abs(u-v)<1e-12 for u,v in zip(logged["rotation_tolerance_rad_raw"],call["clipped_prediction"],strict=True))
            record=dict(index=index,step=step,case=case,reset_rgb_sha256=reset,checkpoint_sha256=cksha,
                        protocol_sha256=hashlib.sha256((here/"protocol.json").read_bytes()).hexdigest(),
                        tolerance_mode=p["tolerance_mode"],attempt=tag,invalid_action=invalid,result=result,
                        seconds=time.time()-started,turns=calls,rollout=frames)
            record["video"]=env.publish_video(out,index)
            tmp=Path(temp)/"result.gz"
            with gzip.open(tmp,"wt",compresslevel=2) as f:
                json.dump(record,f,default=lambda x:x.tolist(),separators=(",",":"))
            os.link(tmp,target)
            print(step,index,task,seed,result["success"],result["termination_reason"],len(frames),flush=True)
        finally:
            env.close()


if __name__=="__main__":
    one(int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4]),sys.argv[5],sys.argv[6])
