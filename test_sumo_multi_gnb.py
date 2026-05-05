from numpy.random import default_rng

from scenario_creator import create_env
from multi_gnb_wrapper import MultiGNBWrapper


def main():
    rng = default_rng(seed=42)

    env0 = create_env(rng=rng, n=0, node_id=0)
    env1 = create_env(rng=rng, n=0, node_id=1)

    node_b0 = env0.unwrapped.node_b
    node_b1 = env1.unwrapped.node_b

    env = MultiGNBWrapper(
        gnb_list=[node_b0, node_b1],
        use_sumo_mobility=True,
    )

    env.reset()
    ue_id = env.add_ue(x=0.0, y=0.0)

    for step in range(1, 6):
        action = env.action_space.sample()
        env.step(action)

        ue_metrics = env.get_ue_radio_metrics(ue_id)
        print(
            f"Step {step} | "
            f"UE pos=({ue_metrics['x']:.2f}, {ue_metrics['y']:.2f}) | "
            f"UE SINR={ue_metrics['sinr_db']:.2f} dB | "
            f"serving gNB={ue_metrics['serving_gnb']}"
        )
    if env.sumo is not None:
        env.sumo.close()


if __name__ == "__main__":
    main()
