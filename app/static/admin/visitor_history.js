let visitorData = [];

async function loadVisitors(){

    const response =
        await fetch("/api/visitors");

    visitorData =
        await response.json();

    renderVisitors(visitorData);

}

function renderVisitors(data){

    const list =
        document.getElementById("visitor-list");

    list.innerHTML = "";

    if(data.length === 0){

        list.innerHTML =
            "<h3>No visitor history found.</h3>";

        return;

    }

    data.forEach(item=>{

        list.innerHTML += `

        <div class="knowledge-card">

            <h3>${item.visit_time}</h3>

            <p><b>🌐 IP Address</b></p>

            <pre>${item.ip}</pre>

            <button
                onclick="deleteVisitor(${item.id})">

                🗑 Delete

            </button>

        </div>

        <br>

        `;

    });

}

function searchVisitor(){

    const keyword =
        document
        .getElementById("search-box")
        .value
        .toLowerCase();

    const filtered =
        visitorData.filter(item=>

            item.ip
                .toLowerCase()
                .includes(keyword)

        );

    renderVisitors(filtered);

}

async function deleteVisitor(id){

    const ok =
        confirm("Delete this visitor?");

    if(!ok){

        return;

    }

    const response =
        await fetch(
            `/api/visitors/${id}`,
            {
                method:"DELETE"
            }
        );

    const result =
        await response.json();

    if(result.success){

        loadVisitors();

    }

}

async function deleteAllVisitors(){

    const ok =
        confirm("Delete ALL visitors?");

    if(!ok){

        return;

    }

    const response =
        await fetch(
            "/api/visitors",
            {
                method:"DELETE"
            }
        );

    const result =
        await response.json();

    if(result.success){

        loadVisitors();

    }

}

loadVisitors();