async function loadAnalytics(){

    const response =
        await fetch("/api/analytics");

    const data =
        await response.json();

    new Chart(

        document.getElementById("analyticsChart"),

        {

            type:"bar",

            data:{

                labels:[

                    "Visitors",

                    "Messages",

                    "Knowledge",

                    "Unknown"

                ],

                datasets:[

                    {

                        label:"Statistics",

                        data:[

                            data.visitors,

                            data.messages,

                            data.knowledge,

                            data.unknown

                        ]

                    }

                ]

            }

        }

    );

}

loadAnalytics();