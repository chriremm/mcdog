from setuptools import setup

package_name = "mcdog_control"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Christian Remmelberger",
    maintainer_email="cremmelberge@student.ethz.ch",
    description="RL policy runner, leg odometry and gamepad mode switching for mcdog",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "policy_node = mcdog_control.policy_node:main",
            "joy_modes = mcdog_control.joy_modes:main",
            "odometry_node = mcdog_control.odometry_node:main",
        ],
    },
)
