from dart_sim.cli import build_parser


def test_cli_exposes_public_commands():
    parser = build_parser()
    assert parser.parse_args(["validate-config", "config.yaml"]).command == "validate-config"
    assert parser.parse_args(["inspect", "frame.fits"]).command == "inspect"
    args = parser.parse_args(
        [
            "simulate",
            "--config",
            "config.yaml",
            "--input-mode",
            "template",
            "--output-dir",
            "output/run",
        ]
    )
    assert args.command == "simulate"
    assert args.input_mode == "template"
