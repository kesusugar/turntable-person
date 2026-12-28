"""run_locked.py --lock DIR --name WHO [--wait 40] [--limit 30] [--log FILE] -- COMMAND ... : one heavy job (or one Godot) at a time. Takes the lock folder, runs, ALWAYS gives it back; stops the whole job after --limit minutes.
Exit code: the command's; 97 = no lock within --wait minutes (somebody else works: do not delete their lock), 98 = stopped as too long."""
import argparse, os, sys, time, subprocess, signal
a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument('--lock', required=True); a.add_argument('--name', required=True); a.add_argument('--wait', type=float, default=40); a.add_argument('--limit', type=float, default=30); a.add_argument('--log'); a.add_argument('cmd', nargs=argparse.REMAINDER); a = a.parse_args(); cmd = a.cmd[1:] if a.cmd[:1] == ['--'] else a.cmd
if not cmd: sys.exit('no command after --')
t = time.time()
while True:
    try: os.mkdir(a.lock); break
    except FileExistsError:
        if time.time() - t > a.wait * 60:
            try: who = open(a.lock + '/who').read()
            except OSError: who = '?'
            print('no lock, held by', who); sys.exit(97)
        time.sleep(2)
code = 98
try:
    open(a.lock + '/who', 'w').write('%s pid %d since %s' % (a.name, os.getpid(), time.strftime('%H:%M:%S'))); lg = open(a.log, 'w') if a.log else None; print('lock after %.0f s' % (time.time() - t), flush=True); t = time.time(); win = os.name == 'nt'
    p = subprocess.Popen(cmd, stdout=lg, stderr=subprocess.STDOUT if lg else None, stdin=subprocess.DEVNULL, **({} if win else dict(start_new_session=True)))
    try: code = p.wait(a.limit * 60); print('ended with %d after %.0f s' % (code, time.time() - t))
    except (subprocess.TimeoutExpired, KeyboardInterrupt): subprocess.run(['taskkill', '/PID', str(p.pid), '/T', '/F'], capture_output=True) if win else os.killpg(p.pid, signal.SIGKILL); p.wait(); print('STOPPED after %.0f s' % (time.time() - t))
finally:
    try: os.remove(a.lock + '/who')
    except OSError: pass
    os.rmdir(a.lock)
sys.exit(code)