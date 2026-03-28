import os
import time
import numpy as np
import streamlit as st

from cow_and_bull_ai.env.bulls_and_cows_env import BullsAndCowsEnv
from cow_and_bull_ai.models.agent import DQNAgent


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT_DIR, "results")


HIDDEN = {2: 256, 3: 384, 4: 512}


@st.cache_resource
def load_agent(num_digits: int):
    env = BullsAndCowsEnv(num_digits=num_digits)
    agent = DQNAgent(
        state_size=env.state_size,
        n_actions=env.n_actions,
        hidden=HIDDEN.get(num_digits, 512),
    )

    ckpt = None
    for fname in [f"best_{num_digits}digit.pt", f"final_{num_digits}digit.pt"]:
        p = os.path.join(RESULTS_DIR, fname)
        if os.path.exists(p):
            ckpt = p
            break

    if ckpt:
        agent.load(ckpt)
    agent.epsilon = 0.0
    return agent, env, ckpt


def start_new_game(num_digits: int, secret: str | None = None):
    agent, env, ckpt = load_agent(num_digits)
    state = env.reset(secret=secret)
    st.session_state.game = {
        "num_digits": num_digits,
        "state": state,
        "env_secret": env.secret,  # shown optionally
        "steps": [],
        "ckpt": ckpt,
    }


def main():
    st.set_page_config(page_title="Bulls & Cows — DQN AI", layout="wide")
    st.title("Bulls & Cows — Deep Q-Learning (DQN) AI")

    with st.sidebar:
        st.subheader("Mode")
        num_digits = st.selectbox("Number of digits", [2, 3, 4], index=1)
        reveal = st.toggle("Reveal secret (debug)", value=False)
        col_a, col_b = st.columns(2)
        if col_a.button("New game", use_container_width=True):
            start_new_game(num_digits)
        if col_b.button("Reset cache", use_container_width=True):
            load_agent.clear()
            st.toast("Cache cleared. Reloaded next time.")

        st.divider()
        st.subheader("Run AI")
        auto_play = st.toggle("Auto-play until done", value=False)
        delay_ms = st.slider("Auto-play delay (ms)", 0, 800, 150, step=50)

    if "game" not in st.session_state:
        start_new_game(num_digits)

    g = st.session_state.game
    if g["num_digits"] != num_digits:
        start_new_game(num_digits)
        g = st.session_state.game

    agent, env, ckpt = load_agent(num_digits)
    # Rebuild env to current in-session history
    env.reset(secret=g["env_secret"])
    for guess, bulls, cows in g["steps"]:
        env.guesses.append((guess, bulls, cows))
        env.step_count += 1
    g["state"] = env._get_state()

    left, right = st.columns([1.1, 1.0])

    with left:
        st.subheader("Game")
        if ckpt:
            st.caption(f"Loaded model: `{os.path.basename(ckpt)}`")
        else:
            st.warning("No trained checkpoint found yet. Train first using `python main.py train`.")

        if reveal:
            st.info(f"Secret: `{env.secret}`")

        if st.button("AI: next guess", type="primary", use_container_width=True, disabled=ckpt is None):
            used = env.used_actions()
            consistent = env.consistent_actions()
            action_idx = agent.select_action(g["state"], used, consistent)
            next_state, reward, done, info = env.step(action_idx)
            g["state"] = next_state
            g["steps"].append((info["guess"], info["bulls"], info["cows"]))
            st.toast(f"Guess: {info['guess']}  |  Bulls={info['bulls']} Cows={info['cows']}  |  Reward={reward:.1f}")
            if done:
                if info["won"]:
                    st.success(f"Solved in {env.step_count} step(s). Secret was `{env.secret}`.")
                else:
                    st.error(f"Failed in {env.step_count} step(s). Secret was `{env.secret}`.")

        if auto_play and ckpt is not None:
            # run until done
            while True:
                used = env.used_actions()
                consistent = env.consistent_actions()
                action_idx = agent.select_action(g["state"], used, consistent, action_space=env.action_space)
                next_state, reward, done, info = env.step(action_idx)
                g["state"] = next_state
                g["steps"].append((info["guess"], info["bulls"], info["cows"]))
                if delay_ms:
                    time.sleep(delay_ms / 1000.0)
                if done:
                    break
            st.rerun()

        st.divider()
        st.subheader("History")
        if not g["steps"]:
            st.write("No guesses yet.")
        else:
            rows = []
            for i, (guess, bulls, cows) in enumerate(g["steps"], start=1):
                rows.append(
                    {
                        "Step": i,
                        "Guess": guess,
                        "Bulls": bulls,
                        "Cows": cows,
                        "Consistent remaining": len(env.consistent_actions()),
                    }
                )
            st.dataframe(rows, use_container_width=True, hide_index=True)

    with right:
        st.subheader("AI reasoning (Q-values)")
        if ckpt is None:
            st.write("Train a model first to see Q-values.")
        else:
            q = agent._get_q_values(g["state"])
            used = env.used_actions()
            consistent = env.consistent_actions()
            candidates = list((consistent - used) or (set(range(env.n_actions)) - used))
            if not candidates:
                candidates = list(range(env.n_actions))
            topk = min(12, len(candidates))
            cand_q = [(i, float(q[i])) for i in candidates]
            cand_q.sort(key=lambda x: x[1], reverse=True)
            best = cand_q[:topk]

            st.caption(f"Consistent candidates: **{len(consistent)}** / {env.n_actions} (after pruning)")
            table = []
            for idx, val in best:
                table.append(
                    {
                        "Guess": env.action_space[idx],
                        "Q": val,
                        "Used?": idx in used,
                    }
                )
            st.dataframe(table, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()

