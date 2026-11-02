from setuptools import setup

package_name = "mcdog_web"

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
    description="Web remote control for mcdog",
    license="Apache-2.0",
    entry_points={"console_scripts": ["web_node = mcdog_web.web_node:main"]},
)
