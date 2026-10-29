from setuptools import setup

package_name = "mcdog_driver"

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
    description="STS3215 servo bus bridge and BNO055 IMU node for mcdog",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "servo_bridge = mcdog_driver.servo_bridge:main",
            "imu_bno055 = mcdog_driver.imu_bno055:main",
        ],
    },
)
