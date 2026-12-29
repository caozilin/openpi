"""Only synthetic process state. No real signal or GPU access."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
import os
import signal
import select_gpus
import capacity_guard as g

ok=(44*g.GIB, 9*g.GIB, 125000001)
low=(21*g.GIB,9*g.GIB,108963280)
class TestGuard(unittest.TestCase):
    def scenario(self,inputs,expected,st='S',owns=False):
        with TemporaryDirectory() as d:
            root=Path(d)
            for f in ['start.sh','select_gpus.py']:
                (root/f).write_bytes((Path(__file__).parent/f).read_bytes())
            token=root/'token'
            if owns:token.write_text(g.TAG+'\n')
            signals=[]
            def send(fd,sig):
                nonlocal st
                self.assertEqual(fd,1234567890)
                self.assertIn(sig,(signal.SIGSTOP,signal.SIGCONT))
                st='T' if sig==signal.SIGSTOP else 'S'
                signals.append(sig)
            def advance(*args):
                if not inputs:raise StopIteration
            def getres():return inputs.pop(0)
            old=Path.cwd()
            try:
                os.chdir(root)
                with patch.multiple(g,ROOT=root,TOKEN=token,current=lambda:st,resources=getres,log=lambda *a,**k:None,__file__=str(root/'capacity_guard.py')),patch.object(g.os,'pidfd_open',create=True,return_value=1234567890),patch.object(g.signal,'pidfd_send_signal',create=True,side_effect=send),patch.object(select_gpus,'snapshot',return_value={}),patch.object(g.time,'sleep',side_effect=advance):
                    try:g.run()
                    except StopIteration:pass
            finally:os.chdir(old)
            self.assertEqual(signals,expected)
            self.assertFalse(token.exists())
    def test_wait_then_continue(self):
        self.scenario([low,low,ok,ok],[signal.SIGSTOP,signal.SIGCONT])
    def test_restart_owned_wait(self):
        self.scenario([low,ok],[signal.SIGCONT],st='T',owns=True)
    def test_never_resume_foreign_stop(self):
        self.scenario([ok],[],st='T')
    def test_no_wait(self):
        self.scenario([ok],[])
    def test_finished(self):
        self.scenario([],[],st=None)
if __name__=='__main__':unittest.main(verbosity=2)
